"""Devices, mesh, diagnostics, updates and Blender routes (moved out of api.create_app; registered by register(app, ctx))."""

# no `from __future__ import annotations`: FastAPI must resolve the route signatures at runtime

import uuid
from urllib.parse import urlparse

from typing import Optional

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from localmesh.api import (  # noqa: F401  (api is loaded: create_app calls register)
    AddMeshPeerRequest, BlenderRunRequest, DeviceAddRequest, MeshPreferenceRequest, PairConfirmRequest, PairJoinRequest,
    RpcWorkersRequest, _log,
)
from localmesh.hardware.profiler import HardwareProfiler
from localmesh.mesh.advisor import recommend_mesh_setup
from localmesh.mesh.coordinator import HOP_HEADER, MeshCoordinator, MeshPeer, is_self_url, local_addresses
from localmesh.mesh.discovery import discover_all_peers
from localmesh.registry.catalog import SpecialistRole
from localmesh.runtime.backend import LlamaServerBackend
from localmesh.runtime.blender_exec import find_blender_binary, run_blender_script
from localmesh.runtime.downloader import find_rpc_server, install_llama_server
from localmesh.updater import apply_app_update, check_app_update


class MediaForwardRequest(BaseModel):
    """PUT /api/mesh/forward: one media kind (images, video, music, parts) on one peer: off, on or prefer."""

    model_config = ConfigDict(extra="forbid")
    peer: str = Field(min_length=1, max_length=80)
    kind: str = Field(min_length=1, max_length=20)
    mode: str = Field(min_length=1, max_length=10)


def register(app, ctx) -> None:
    from localmesh.node_caps import CachedCapabilities

    #: this node's capabilities, a few seconds of cache (the route preview asks often; the image worker is probed)
    ctx.node_capabilities = CachedCapabilities(lambda: ctx)

    @app.get("/api/devices")
    def list_devices(request: Request) -> dict:
        ctx._require_owner(request)
        if ctx.device_tokens is None:
            return {"enabled": False, "devices": []}
        return {"enabled": True, "devices": ctx.device_tokens.list()}

    @app.post("/api/devices")
    def add_device(req: DeviceAddRequest, request: Request) -> dict:
        ctx._require_owner(request)
        if ctx.device_tokens is None:
            raise HTTPException(status_code=400, detail="This server runs without an access token, so there is nothing to revoke per device.")
        try:
            device, token = ctx.device_tokens.add(req.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        base = str(request.base_url).rstrip("/")
        # shown once: the server keeps only a hash of the token
        return {"device": device, "token": token, "link": f"{base}/?token={token}", "devices": ctx.device_tokens.list()}

    @app.delete("/api/devices/{device_id}")
    def revoke_device(device_id: str, request: Request) -> dict:
        ctx._require_owner(request)
        if ctx.device_tokens is None or not ctx.device_tokens.revoke(device_id):
            raise HTTPException(status_code=404, detail="No such device.")
        return {"devices": ctx.device_tokens.list()}

    @app.get("/api/mesh")
    def mesh_status() -> dict:
        coord: MeshCoordinator = ctx.state["mesh"]
        probed = coord.probe_all() if coord.peers else []
        rpc_workers_cur = list(getattr(ctx.backend, "rpc_workers", []))
        rpc_sup = bool(ctx.backend.supports_rpc()) if hasattr(ctx.backend, "supports_rpc") else False
        advice = recommend_mesh_setup(
            ctx.state["profile"],
            probed,
            rpc_workers=rpc_workers_cur,
            rpc_supported=rpc_sup,
            registry=ctx.registry,
        )
        return {
            "enabled": bool(coord.peers),
            "preferred_node": coord.preferred_node,
            "peers": [p.model_dump() for p in probed],
            "advice": advice.model_dump(),
        }

    @app.get("/api/node/capabilities")
    def node_capabilities() -> dict:
        """What this node can do, for the other mesh nodes (peer scope). Never a token, a worker URL or a path."""
        return ctx.node_capabilities()

    @app.get("/api/mesh/catalogue")
    def mesh_catalogue() -> dict:
        """This node and every peer with its state and what it can do, from the background-refreshed cache (a
        peer is never asked on this request: one not fetched yet shows as "configured")."""
        coord: MeshCoordinator = ctx.state["mesh"]
        return {
            "self": ctx.node_capabilities(),
            "preferred_node": coord.preferred_node,
            "peers": ctx.peer_catalogue.snapshot(),
            "ttl_s": ctx.peer_catalogue.ttl_s,
        }

    @app.get("/api/mesh/advice")
    def mesh_advice() -> dict:
        coord: MeshCoordinator = ctx.state["mesh"]
        probed = coord.probe_all() if coord.peers else []
        rpc_workers_cur = list(getattr(ctx.backend, "rpc_workers", []))
        rpc_sup = bool(ctx.backend.supports_rpc()) if hasattr(ctx.backend, "supports_rpc") else False
        return recommend_mesh_setup(
            ctx.state["profile"],
            probed,
            rpc_workers=rpc_workers_cur,
            rpc_supported=rpc_sup,
            registry=ctx.registry,
        ).model_dump()

    @app.get("/api/mesh/discover")
    def mesh_discover() -> dict:
        found = discover_all_peers(timeout_s=1.2)
        mine = local_addresses()
        # never offer this very node as a peer (LAN scan also hears our own announcement)
        found = [p for p in found if not is_self_url(f"http://{p.host}:{p.port}", ctx.advertise_port, addresses=mine)]
        return {"discovered": [p.model_dump() for p in found]}

    @app.post("/api/mesh/peers")
    def mesh_add_peer(req: AddMeshPeerRequest, request: Request = None) -> dict:
        ctx._require_owner(request)
        if is_self_url(req.url.strip(), ctx.advertise_port):
            raise HTTPException(status_code=400, detail="That address is this LocalMesh node itself, not another machine.")
        roles = [SpecialistRole.REASONER, SpecialistRole.CODER, SpecialistRole.WRITER]
        if req.roles:
            try:
                roles = [SpecialistRole(r.strip().lower()) for r in req.roles if r.strip()]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid specialist role: {exc}") from exc
        peer_obj = MeshPeer(
            name=req.name.strip(),
            url=req.url.strip(),
            engine=req.engine,
            tier=req.tier,
            roles=roles,
            model_map=req.model_map,
            api_key=req.api_key,
            enabled=True,
        )
        coord: MeshCoordinator = ctx.state["mesh"]
        coord.add_peer(peer_obj)
        ctx.peer_catalogue.forget(peer_obj.name)  # a re-paired peer is not "unauthorized" until fetched again
        ctx.peer_catalogue.refresh_in_background()
        try:
            coord.save_state(ctx.mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
        health_res = coord.probe_peer(peer_obj)
        return {"status": "ok", "peer": health_res.model_dump()}

    def _forward_state(request: Optional[Request]) -> dict:
        try:
            ctx._require_owner(request)
            can_edit = True
        except HTTPException:
            can_edit = False
        return {"rules": ctx.forwarder.rules(), "kinds": ["images", "video", "music", "parts"],
                "modes": ["off", "on", "prefer"], "can_edit": can_edit}

    @app.get("/api/mesh/forward")
    def mesh_forward_rules(request: Request) -> dict:
        """Which media kinds this node sends to which GPU node (#151): off unless the owner allowed it."""
        return _forward_state(request)

    @app.put("/api/mesh/forward")
    def mesh_forward_set(req: MediaForwardRequest, request: Request) -> dict:
        """Allow ("on": there or refused; "prefer": there, else here) or stop ("off") forwarding one media kind
        to one peer. Owner only; one node per kind (allowing it here moves it from another peer)."""
        ctx._require_owner(request)
        try:
            ctx.forwarder.set_rule(req.peer.strip(), req.kind.strip(), req.mode.strip())
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return _forward_state(request)

    @app.post("/api/mesh/preference")
    def mesh_set_preference(req: MeshPreferenceRequest, request: Request = None) -> dict:
        ctx._require_admin(request)
        coord: MeshCoordinator = ctx.state["mesh"]
        pref = coord.set_preferred_node(req.preferred_node)
        try:
            coord.save_state(ctx.mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
        return {"status": "ok", "preferred_node": pref}

    @app.get("/api/mesh/rpc")
    def mesh_rpc_status() -> dict:
        workers = list(getattr(ctx.backend, "rpc_workers", []))
        supported = bool(ctx.backend.supports_rpc()) if hasattr(ctx.backend, "supports_rpc") else False
        try:
            rpc_bin = find_rpc_server(ctx.resolved_bin_dir)
        except OSError:
            rpc_bin = None
        return {
            "workers": workers,
            "supported": supported,
            "rpc_server_installed": rpc_bin is not None,
        }

    @app.post("/api/mesh/rpc")
    def mesh_set_rpc_workers(req: RpcWorkersRequest, request: Request = None) -> dict:
        ctx._require_owner(request)
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in req.workers:
            w = LlamaServerBackend.normalize_rpc_worker(raw) if raw and raw.strip() else ""
            if w and w not in seen:
                seen.add(w)
                cleaned.append(w)
        if hasattr(ctx.backend, "rpc_workers"):
            ctx.backend.rpc_workers = cleaned
            ctx.state["pool"].unload_all()
        supported = bool(ctx.backend.supports_rpc()) if hasattr(ctx.backend, "supports_rpc") else False
        return {"status": "ok", "workers": cleaned, "supported": supported}

    @app.delete("/api/mesh/peers/{peer_name}")
    def mesh_remove_peer(peer_name: str, request: Request = None) -> dict:
        ctx._require_owner(request)
        coord: MeshCoordinator = ctx.state["mesh"]
        removed = coord.remove_peer(peer_name)
        ctx.peer_catalogue.forget(peer_name)
        if removed:
            try:
                coord.save_state(ctx.mesh_state_path)
            except Exception:
                _log.exception("could not save the mesh state")
        return {"status": "ok", "removed": removed, "preferred_node": coord.preferred_node}

    @app.post("/api/mesh/pair/start")
    def mesh_pair_start(request: Request = None) -> dict:
        ctx._require_owner(request)  # a device token must not be able to mint itself a peer (or the owner's) token
        session = ctx.pairing_mgr.start_pairing()
        return session.model_dump()

    @app.post("/api/mesh/pair/confirm")
    def mesh_pair_confirm(req: PairConfirmRequest) -> dict:
        res = ctx.pairing_mgr.confirm_pin(req.pin, joiner=req.name)
        if res is None:
            raise HTTPException(status_code=401, detail="Invalid or expired pairing PIN.")
        return res

    @app.post("/api/mesh/pair/join")
    def mesh_pair_join(req: PairJoinRequest, request: Request = None) -> dict:
        """Joining side of PIN pairing: redeem the PIN shown on the remote node and store its token."""
        ctx._require_owner(request)
        import httpx as _httpx

        base = req.url.strip().rstrip("/")
        if not base.startswith(("http://", "https://")):
            base = "http://" + base
        if is_self_url(base, ctx.advertise_port):
            raise HTTPException(status_code=400, detail="That address is this LocalMesh node itself, not another machine.")
        try:
            r = _httpx.post(f"{base}/api/mesh/pair/confirm", json={"pin": req.pin.strip(), "name": ctx.pairing_mgr.node_name},
                            timeout=6.0)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Could not reach {base}: {exc}") from exc
        if r.status_code != 200:
            detail = "Wrong or expired PIN." if r.status_code == 401 else f"Remote node answered HTTP {r.status_code}."
            raise HTTPException(status_code=400, detail=detail)
        data = r.json()
        name = (req.name or str(data.get("node_name") or "") or urlparse(base).hostname or "mesh-peer").strip()
        peer_obj = MeshPeer(
            name=name,
            url=base,
            engine="localmesh",
            tier=req.tier,
            api_key=data.get("token") or None,
            enabled=True,
        )
        coord: MeshCoordinator = ctx.state["mesh"]
        coord.add_peer(peer_obj)
        ctx.peer_catalogue.forget(peer_obj.name)  # a re-paired peer is not "unauthorized" until fetched again
        ctx.peer_catalogue.refresh_in_background()
        try:
            coord.save_state(ctx.mesh_state_path)
        except Exception:
            _log.exception("could not save the mesh state")
        health_res = coord.probe_peer(peer_obj)
        return {"status": "ok", "peer": health_res.model_dump(), "authenticated": bool(peer_obj.api_key)}

    @app.get("/api/diagnostics")
    def diagnostics(request: Request = None) -> dict:
        live = HardwareProfiler.live_telemetry()
        pool_stats = ctx.state["pool"].stats()
        coord: MeshCoordinator = ctx.state["mesh"]
        local_entry = {
            "name": f"{live.hostname} (This Device)",
            "url": "local",
            "is_local": True,
            "online": True,
            "engine": ctx.backend.__class__.__name__,
            "latency_ms": 0.0,
            "hostname": live.hostname,
            "tier": int(ctx.state["profile"].tier),
            "tier_label": ctx.state["profile"].tier.label,
            "cpu_pct": live.cpu_pct,
            "ram_used_gb": live.ram_used_gb,
            "ram_total_gb": live.ram_total_gb,
            "disk_free_gb": live.disk_free_gb,
            "gpus": [g.model_dump() for g in live.gpus],
            "loaded_models": pool_stats.loaded_model_ids,
        }
        # A peer asking for our diagnostics must not trigger us to ask our peers (A<->B infinite recursion).
        is_peer_hop = bool(request is not None and request.headers.get(HOP_HEADER))
        remote_entries = coord.probe_all_diagnostics(timeout_s=2.0) if coord.peers and not is_peer_hop else []
        mesh_nodes = [local_entry, *remote_entries]
        online_nodes = [n for n in mesh_nodes if n.get("online")]
        total_ram = round(sum(float(n.get("ram_total_gb") or 0.0) for n in online_nodes), 1)
        total_vram = round(
            sum(float(g.get("vram_total_gb") or 0.0) for n in online_nodes for g in (n.get("gpus") or [])),
            1,
        )
        used_vram = round(
            sum(float(g.get("vram_used_gb") or 0.0) for n in online_nodes for g in (n.get("gpus") or [])),
            1,
        )
        return {
            "node": live.model_dump(),
            "loaded_models": pool_stats.loaded_model_ids,
            "pool_used_gb": pool_stats.used_memory_gb,
            "pool_budget_gb": pool_stats.memory_budget_gb,
            "mesh_nodes": mesh_nodes,
            "mesh_summary": {
                "online_nodes": len(online_nodes),
                "total_nodes": len(mesh_nodes),
                "total_ram_gb": total_ram,
                "total_vram_gb": total_vram,
                "used_vram_gb": used_vram,
                "preferred_node": coord.preferred_node,
            },
        }

    @app.post("/api/pool/unload")
    def unload_pool() -> dict:
        ctx.state["pool"].unload_all()
        return {"status": "ok", "loaded_models": [], "used_memory_gb": 0.0}

    @app.get("/api/app/update")
    def app_update_check() -> dict:
        return check_app_update().model_dump()

    @app.post("/api/app/update")
    def app_update_apply(request: Request = None) -> dict:
        ctx._require_owner(request)
        job_log = getattr(ctx, "job_log", None)
        if job_log is not None:
            job_log.flush()  # a job created a moment ago must count
        res = apply_app_update(jobs_path=getattr(job_log, "path", None))
        if res.refused:  # jobs running, or an install the user updates by hand: nothing was changed
            raise HTTPException(status_code=409, detail=res.message)
        if not res.updated and "Could not" in res.message:
            raise HTTPException(status_code=500, detail=res.message)
        return res.model_dump()

    @app.get("/api/tools/blender")
    def blender_tool_status() -> dict:
        b = find_blender_binary()
        # "installed" means usable here: a node that does not allow Blender is skipped by peers looking for one
        return {"installed": b is not None and ctx.allow_blender, "found": b is not None, "allowed": ctx.allow_blender,
                "path": str(b) if b else None}

    @app.post("/api/tools/blender/run")
    def blender_tool_run(req: BlenderRunRequest, request: Request = None) -> dict:
        # Blender runs arbitrary Python (the AST check is a lint, not a sandbox): local or authenticated callers only.
        ctx._require_admin(request)
        is_peer_hop = bool(request is not None and request.headers.get(HOP_HEADER))
        if find_blender_binary() is not None and not ctx.allow_blender and is_peer_hop:
            raise HTTPException(status_code=403, detail="Blender is installed on this node but not allowed "
                                                        "(start it with --allow-blender).")
        if find_blender_binary() is None or not ctx.allow_blender:
            if is_peer_hop:
                raise HTTPException(status_code=404, detail="Blender is not installed on this node.")
            # Proxy to an online LocalMesh peer that actually has Blender (e.g. GPU PC from a Mac).
            import httpx as _httpx

            coord: MeshCoordinator = ctx.state["mesh"]
            remote_errors: list[str] = []
            for peer in coord.peers:
                if peer.engine != "localmesh" or not peer.enabled:
                    continue
                if coord.preferred_node not in ("auto", "", None, peer.name):
                    continue
                headers = {**peer.auth_headers(), HOP_HEADER: "1"}
                try:
                    st = _httpx.get(f"{peer.base_url}/api/tools/blender", headers=headers, timeout=3.0)
                    if st.status_code != 200 or not st.json().get("installed"):
                        continue
                    r = _httpx.post(
                        f"{peer.base_url}/api/tools/blender/run",
                        headers=headers,
                        json=req.model_dump(),
                        timeout=120.0,
                    )
                except Exception as exc:
                    remote_errors.append(f"{peer.name}: {exc}")
                    continue
                if r.status_code == 200:
                    return r.json()
                try:
                    detail = r.json().get("detail")
                except Exception:
                    detail = r.text[:300]
                # The peer ran the script and it failed: surface its real error instead of "not installed".
                raise HTTPException(status_code=r.status_code, detail=f"[{peer.name}] {detail}")
            msg = "Blender executable not found on this machine or on any reachable mesh peer."
            if remote_errors:
                msg += " Peer errors: " + "; ".join(remote_errors)
            raise HTTPException(status_code=404, detail=msg)
        res = run_blender_script(req.code)
        if res.blocked_reason:
            raise HTTPException(status_code=400, detail=res.blocked_reason)
        if not res.glb_base64 and not res.preview_png:
            err = (res.stderr or res.stdout or "Blender finished without producing a 3D GLB scene.").strip()[-400:]
            raise HTTPException(status_code=500, detail=err)
        artifacts: list[dict] = []
        if res.glb_base64:
            artifacts.append(
                {
                    "id": f"art-3d-{uuid.uuid4().hex[:6]}",
                    "kind": "model3d",
                    "title": "Blender 3D Scene (Interactive)",
                    "filename": req.filename if req.filename.endswith(".glb") else "scene.glb",
                    "language": "glb",
                    "content": res.glb_base64,
                }
            )
        if res.preview_png:
            artifacts.append(
                {
                    "id": f"art-img-{uuid.uuid4().hex[:6]}",
                    "kind": "image",
                    "title": "Blender Render Preview",
                    "filename": "render.png",
                    "language": "png",
                    "content": res.preview_png,
                }
            )
        return {
            "status": "ok",
            "elapsed_ms": res.elapsed_ms,
            "glb_size_bytes": res.glb_size_bytes,
            "artifacts": artifacts,
            "stdout": res.stdout,
        }

    @app.post("/api/engine/update")
    def update_engine(request: Request = None) -> dict:
        ctx._require_owner(request)
        if ctx.mock:
            return {"status": "ok", "release_tag": "mock", "binary_path": "mock"}
        ctx.state["pool"].unload_all()
        cur_profile = ctx.state["profile"]
        prefer_cuda = any(g.vendor == "nvidia" for g in cur_profile.gpus)
        prefer_vulkan = any(g.vendor in {"amd", "intel"} for g in cur_profile.gpus) and not prefer_cuda
        try:
            res = install_llama_server(
                bin_dir=ctx.resolved_bin_dir,
                prefer_cuda=prefer_cuda,
                prefer_vulkan=prefer_vulkan,
                force=True,
            )
            return {
                "status": "ok",
                "release_tag": res.release_tag,
                "binary_path": str(res.binary_path),
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Engine update failed: {exc}") from exc
