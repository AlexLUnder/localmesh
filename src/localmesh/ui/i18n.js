// Lightweight UI localisation (gettext-style: the English text is the key).
//
// * Static HTML, attributes (placeholder / title / aria-label) and every node added later
//   (toasts, panels, cards) are translated automatically by a MutationObserver.
// * Model output, user text, code and chat titles are never touched (see SKIP_SELECTOR).
// * Language: saved preference ("it" | "en"), otherwise the browser language.
//
// To add a string: put the English text as key in IT (exact match after trimming whitespace)
// or add a [RegExp, replacement] pair to IT_PATTERNS for text with runtime values.
// CI runs scripts/i18n_check.mjs: a fixed UI string with no entry here fails the build
// (names that stay the same in Italian go in scripts/i18n_same.txt).

const STORAGE_KEY = "lm_lang";

export const SUPPORTED_LANGS = { en: "English", it: "Italiano" };

const IT = {
  // export (#154)
  "Data": "Dati",
  "Every project and chat as one .zip, with a manifest and SHA-256 fingerprints. Tokens and keys are never in it.": "Tutti i progetti e le chat in un unico .zip, con manifest e impronte SHA-256. Token e chiavi non ci sono mai.",
  "Export everything…": "Esporta tutto…",
  "Export everything": "Esporta tutto",
  "Export…": "Esporta…",
  "saved citations": "citazioni salvate",
  "always included": "sempre incluse",
  "instructions": "istruzioni",
  "Instructions": "Istruzioni",
  "Chats and instructions": "Chat e istruzioni",
  "Uploaded files": "File caricati",
  "1 item": "1 elemento",
  "1 agent result": "1 risultato dell'agente",
  "Diffs may contain code from the linked folder.": "Le differenze possono contenere codice della cartella collegata.",
  "Copy of the linked folder": "Copia della cartella collegata",
  "When off, only names and fingerprints are kept.": "Se spenta salvo solo nomi e impronte.",
  "Project memory": "Memoria del progetto",
  "Personal memory": "Memoria personale",
  "a chat": "una chat",
  "1 item seems to contain a key": "1 elemento sembra contenere una chiave",
  "It stays as it is, but check before sharing.": "Resta com'è, ma controlla prima di condividere.",
  "A .zip archive with a manifest and SHA-256 fingerprints": "Archivio .zip con manifest e impronte SHA-256",
  "About": "Circa",
  "Never in the archive:": "Mai nell'archivio:",
  "access tokens, device keys, API keys, mesh node tokens, MCP server settings.": "token di accesso, chiavi dei dispositivi, chiavi API, token dei nodi della rete, impostazioni dei server MCP.",
  "Show": "Mostra",
  "Hide": "Nascondi",
  "Agent result": "Risultato dell'agente",
  "Create archive": "Crea archivio",
  "Starting the export": "Avvio dell'esportazione",
  "You can close this window: Activity shows the export.": "Puoi chiudere questa finestra: Attività mostra l'esportazione.",
  "Archive ready": "Archivio pronto",
  "Try again": "Riprova",
  "Could not start the export:": "Impossibile avviare l'esportazione:",
  "The export failed:": "Esportazione non riuscita:",
  "The export was stopped: no archive was kept.": "Esportazione fermata: nessun archivio è stato tenuto.",
  "Archive downloaded": "Archivio scaricato",
  "Could not download the archive:": "Impossibile scaricare l'archivio:",
  "Could not prepare the export:": "Impossibile preparare l'esportazione:",
  "Reading the data": "Lettura dei dati",
  "Writing the archive": "Scrittura dell'archivio",
  "Checking the archive": "Controllo dell'archivio",
  "Start the export again from its dialog.": "Avvia di nuovo l'esportazione dalla sua finestra.",
  // project sources (#153)
  "Sources": "Fonti",
  "Project sections": "Sezioni del progetto",
  "Upload files": "Carica file",
  "Link folder": "Collega cartella",
  "What I read": "Cosa leggo",
  "Text, Markdown, code, CSV, PDF with text, Excel (up to 5,000 rows). A PDF made of images only cannot be read: export it with text or upload an OCR version. A project chat searches only these sources.": "Testo, Markdown, codice, CSV, PDF con testo, Excel (fino a 5.000 righe). Un PDF fatto di sole immagini non si legge: esportalo con il testo o carica una versione OCR. Una chat del progetto cerca solo in queste fonti.",
  "Could not load the sources:": "Impossibile caricare le fonti:",
  "No sources yet": "Nessuna fonte ancora",
  "Upload files or link a folder: the chats of this project answer from them, and only from them.": "Carica file o collega una cartella: le chat di questo progetto rispondono da queste fonti, e solo da queste.",
  "1 source": "1 fonte",
  "Source options": "Opzioni della fonte",
  "Read again": "Rileggi",
  "Replace": "Sostituisci",
  "Source replaced": "Fonte sostituita",
  "Reading 1 file": "Lettura di 1 file",
  "1 source added": "1 fonte aggiunta",
  "1 file could not be read": "1 file non è leggibile",
  "Could not upload:": "Caricamento non riuscito:",
  "Could not read the source again:": "Impossibile rileggere la fonte:",
  "Source removed": "Fonte rimossa",
  "Could not remove the source:": "Impossibile rimuovere la fonte:",
  "Folder linked": "Cartella collegata",
  "Could not link the folder:": "Impossibile collegare la cartella:",
  "Folders in the Knowledge base of this node:": "Cartelle nella Knowledge base di questo nodo:",
  "No folders in the Knowledge base of this node yet.": "Ancora nessuna cartella nella Knowledge base di questo nodo.",
  "Linked": "Collegata",
  "Or a folder path on this node": "Oppure il percorso di una cartella su questo nodo",
  "e.g. ~/Documents/Kitchen": "es. ~/Documenti/Cucina",
  "It is indexed now and also joins the Knowledge base of this node. A path that does not start with / or a drive starts from your home folder. A whole disk, your home folder or the LocalMesh data folder is refused.": "Viene indicizzata subito ed entra anche nella Knowledge base di questo nodo. Un percorso che non inizia con / o con un'unità parte dalla tua cartella home. Un intero disco, la cartella home o la cartella dei dati di LocalMesh non sono accettati.",
  "Too large to read": "Troppo grande da leggere",
  "Project sources (always on)": "Fonti del progetto (sempre attive)",
  "In a project chat the project's sources are always searched, and only them.": "In una chat del progetto si cerca sempre nelle fonti del progetto, e solo in quelle.",
  "Index and link": "Indicizza e collega",
  "Folder on this node": "Cartella su questo nodo",
  "1 passage": "1 passaggio",
  "file limit reached": "limite di file raggiunto",
  "Partly read": "Letto in parte",
  "Scanned PDF, no text to read": "PDF scansionato, nessun testo da leggere",
  "Encrypted file": "File cifrato",
  "Empty file": "File vuoto",
  "File type not supported": "Tipo di file non supportato",
  "The file could not be read": "Il file non si è potuto leggere",
  "Unreadable": "Non leggibile",
  "Folder not found": "Cartella non trovata",
  "File not found": "File non trovato",
  "moved or deleted": "spostato o cancellato",
  "Reading": "In lettura",
  // projects (#152, D9)
  "Projects": "Progetti",
  "Project": "Progetto",
  "New project": "Nuovo progetto",
  "New project…": "Nuovo progetto…",
  "All projects": "Tutti i progetti",
  "Chats without a project": "Chat senza progetto",
  "No chats without a project.": "Nessuna chat senza progetto.",
  "Group chats by topic: create a project.": "Raggruppa le chat per argomento: crea un progetto.",
  "1 chat": "1 chat",
  "1 project": "1 progetto",
  "archived": "archiviati",
  "Updated today": "Aggiornato oggi",
  "Updated yesterday": "Aggiornato ieri",
  "Updated": "Aggiornato",
  "Remove the project": "Togli il progetto",
  "Start a chat with no project": "Inizia una chat senza progetto",
  "The next message starts a chat with no project.": "Il prossimo messaggio inizia una chat senza progetto.",
  "New chat in": "Nuova chat in",
  "Open the project": "Apri il progetto",
  "Project options": "Opzioni del progetto",
  "Search projects": "Cerca nei progetti",
  "No projects match your search.": "Nessun progetto corrisponde alla ricerca.",
  "No projects yet. A project keeps related chats together.": "Ancora nessun progetto. Un progetto tiene insieme le chat che riguardano la stessa cosa.",
  "This project no longer exists.": "Questo progetto non esiste più.",
  "Project chats": "Chat del progetto",
  "Could not load the chats:": "Impossibile caricare le chat:",
  "No chats yet": "Nessuna chat ancora",
  "Write below: the chat starts inside the project. Existing chats move in from their ⋯ menu.":
    "Scrivi qui sotto: la chat nasce dentro il progetto. Le chat esistenti si spostano qui dal loro menu ⋯.",
  "Could not update the project:": "Impossibile aggiornare il progetto:",
  "Could not create the project:": "Impossibile creare il progetto:",
  "Could not delete the project:": "Impossibile eliminare il progetto:",
  "Pin to top": "Fissa in alto",
  "Project unpinned": "Progetto non più fissato",
  "Project pinned": "Progetto fissato in alto",
  "Project moved back to the list": "Progetto rimesso nell'elenco",
  "Project archived": "Progetto archiviato",
  "Delete…": "Elimina…",
  "Give the project a name.": "Dai un nome al progetto.",
  "Project renamed": "Progetto rinominato",
  "Project created": "Progetto creato",
  "Rename the project": "Rinomina il progetto",
  "Name": "Nome",
  "Colour and initial": "Colore e iniziale",
  "For example: New kitchen": "Per esempio: Cucina nuova",
  "Existing chats are added later, from their ⋯ menu: Move to project…": "Le chat esistenti si aggiungono dopo, dal loro menu ⋯: Sposta nel progetto…",
  "Save": "Salva",
  "Create project": "Crea progetto",
  "Delete the project": "Eliminare il progetto",
  "What happens to its chats?": "Che cosa succede alle sue chat?",
  "Keep its chat": "Tieni la sua chat",
  "Also delete its chat": "Elimina anche la sua chat",
  "They go back to Chats without a project.": "Tornano in Chat senza progetto.",
  "This cannot be undone.": "L'operazione non si può annullare.",
  "Project and its chats deleted": "Progetto e chat eliminati",
  "Project deleted: its chats are kept": "Progetto eliminato: le sue chat restano",
  "No project": "Nessun progetto",
  "Move to project": "Sposta nel progetto",
  "Move to project…": "Sposta nel progetto…",
  "Move": "Sposta",
  "Chat moved to": "Chat spostata in",
  "Chat moved out of the project": "Chat tolta dal progetto",
  "Could not move the chat:": "Impossibile spostare la chat:",
  "Emerald": "Smeraldo",
  "Cyan": "Ciano",
  "Amber": "Ambra",
  "Violet": "Viola",
  "Rose": "Rosa",
  // media forwarded to an allowed GPU node (#151)
  "Not here": "Non qui",
  "Always there": "Sempre lì",
  "There, else here": "Lì, altrimenti qui",
  "Send media jobs to this node": "Invia i lavori multimediali a questo nodo",
  "Off by default. Allowed jobs are made there and their files are copied back here; when it cannot be used the job is refused, unless you choose \"there, else here\".":
    "Spento di default. I lavori consentiti vengono creati lì e i loro file ricopiati qui; se quel nodo non è utilizzabile il lavoro viene rifiutato, a meno che tu non scelga \"lì, altrimenti qui\".",
  "Only the owner can change this.": "Solo il proprietario può cambiarlo.",
  "Saved": "Salvato",
  "Could not save:": "Impossibile salvare:",
  "older version": "versione precedente",
  "Done there, not copied": "Fatto lì, non copiato",
  "Copying": "Copia in corso",
  "Sending to the GPU node": "Invio al nodo GPU",
  "Retry copy": "Riprova la copia",
  "Copying the result": "Copia del risultato in corso",
  "Could not copy the result:": "Impossibile copiare il risultato:",
  // route line and capability catalogue (#148, #150)
  "not sent": "non inviato",
  "Your device": "Il tuo dispositivo",
  "Runs in this browser: nothing leaves your device.": "Gira in questo browser: nulla esce dal tuo dispositivo.",
  "Not sent: the chosen node cannot be used": "Non inviato: il nodo scelto non è utilizzabile",
  "On": "Su",
  "busy, it will wait": "occupato, attenderà",
  "not available": "non disponibile",
  "Not reached yet": "Non ancora contattato",
  "Reachable, nothing ready": "Raggiungibile, niente di pronto",
  "Busy": "Occupato",
  "Access refused": "Accesso rifiutato",
  "Offline": "Non in linea",
  "Incompatible version": "Versione incompatibile",
  "Older version, limited info": "Versione precedente, informazioni limitate",
  "Saved, not contacted yet: the first check runs in the background.":
    "Salvato, non ancora contattato: il primo controllo avviene in background.",
  "It refuses this node's token: pair the two nodes again with a PIN.":
    "Rifiuta il token di questo nodo: abbina di nuovo i due nodi con un PIN.",
  "It speaks another LocalMesh protocol: update both nodes.":
    "Usa un altro protocollo LocalMesh: aggiorna entrambi i nodi.",
  "An older LocalMesh: it works, but tells less about what it can do.":
    "Un LocalMesh precedente: funziona, ma dice meno su cosa sa fare.",
  "No answer: it may be off, asleep or on another network.":
    "Nessuna risposta: potrebbe essere spento, in sospensione o su un'altra rete.",
  "Voice": "Voce",
  "Search by meaning": "Ricerca per significato",
  "not ready": "non pronto",
  "busy": "occupato",
  "missing": "mancante",
  "estimate": "stima",
  // ---- 2026-12-13: timed job phases and measured estimates (#147)
  "Writing the prompt": "Scrittura del prompt",
  "Waiting for the GPU": "In attesa della GPU",
  "Switching the GPU": "Cambio di modello sulla GPU",
  "Loading the model": "Caricamento del modello",
  "Generating": "Generazione",
  "Transferring": "Trasferimento",
  "Saving": "Salvataggio",
  "in all": "in tutto",
  "Usually": "Di solito",
  "without the queue, the GPU switch and the model load": "senza la coda, il cambio di modello e il caricamento",
  "measured runs": "esecuzioni misurate",
  "Took": "Tempi",
  "the chat model writes the lyrics": "il modello di chat scrive il testo",
  "the model writes the part and OpenSCAD checks it": "il modello scrive la parte e OpenSCAD la controlla",
  "waiting for the GPU": "in attesa della GPU",
  // ---- 2026-12-13: resubmit keys and Stop requested / stopped / failed (#146)
  "Stop requested": "Arresto richiesto",
  "Stop requested…": "Arresto richiesto…",
  "Stopped": "Fermato",
  "Stop failed": "Arresto non riuscito",
  "Stop failed:": "Arresto non riuscito:",
  "The job is still starting: try Stop again in a moment.": "Il lavoro sta ancora partendo: premi di nuovo Stop tra un momento.",
  "The job finished before it could stop.": "Il lavoro è finito prima di potersi fermare.",
  "The job ended with an error before it could stop.": "Il lavoro è terminato con un errore prima di potersi fermare.",
  // ---- 2026-12-13: job log, interrupted jobs and Retry (#145)
  "Interrupted": "Interrotto",
  "Retried": "Riprovato",
  "Sent again": "Inviato di nuovo",
  "Could not retry the job:": "Impossibile riprovare il lavoro:",
  "LocalMesh stopped while this job was running (a restart or a crash).": "LocalMesh si è fermato mentre questo lavoro era in corso (un riavvio o un arresto anomalo).",
  "The first image is not kept: start it again from the chat.": "L'immagine iniziale non viene conservata: riavvialo dalla chat.",
  "The reference images are not kept: start it again from the chat.": "Le immagini di riferimento non vengono conservate: riavvialo dalla chat.",
  "Answers are sent again from their chat.": "Le risposte si inviano di nuovo dalla loro chat.",
  "The chat of this job was deleted: it cannot be sent again.": "La chat di questo lavoro è stata eliminata: non si può inviare di nuovo.",
  // ---- 2026-12-13: composer, grouped + menu, removable chips, drafts, resend (#141)
  "Attach": "Allega",
  "File": "File",
  "Photo": "Foto",
  "Search": "Cerca",
  "Web": "Web",
  "external service": "servizio esterno",
  "Knowledge base": "Base di conoscenza",
  "Create": "Crea",
  "3D part": "Parte 3D",
  "Deep thinking": "Ragionamento profondo",
  "On this device": "Su questo dispositivo",
  "offline": "offline",
  "Web search": "Ricerca web",
  "Mode and model": "Modalità e modello",
  "Model": "Modello",
  "Data Analyst": "Analista dati",
  "More options…": "Altre opzioni…",
  "This node": "Questo nodo",
  "Message": "Messaggio",
  "Remove": "Rimuovi",
  "Removed": "Rimosso",
  "Could not remove the attachment:": "Impossibile rimuovere l'allegato:",
  "Not sent.": "Non inviato.",
  "Not sent:": "Non inviato:",
  "connection error": "errore di connessione",
  "Resend": "Invia di nuovo",
  "Compact context": "Compatta il contesto",
  "Summarize earlier turns to free conversation memory": "Riassumi i turni precedenti per liberare memoria della conversazione",
  "Needs Node.js": "Serve Node.js",
  "Install Node.js (nodejs.org) to render parts.": "Installa Node.js (nodejs.org) per generare i pezzi.",
  "The answer was saved after all": "La risposta era stata salvata comunque",
  "CSV, PDF, Excel, code, images": "CSV, PDF, Excel, codice, immagini",
  "Deep thinking allows longer reasoning chains (off = Fast mode)":
    "Il ragionamento profondo consente catene di ragionamento più lunghe (spento = modalità veloce)",
  // ---- 2026-12-13: adaptive home, top bar, Fold / desktop layouts, accessibility (#142, #143)
  "Hello": "Ciao",
  "Good morning": "Buongiorno",
  "Good afternoon": "Buon pomeriggio",
  "Good evening": "Buonasera",
  "What shall we do today?": "Cosa facciamo oggi?",
  "Recent": "Recenti",
  "Yesterday": "Ieri",
  "Ask your files": "Chiedi ai tuoi file",
  "1 file": "1 file",
  "Main": "Principale",
  "Main navigation": "Navigazione principale",
  "Chats": "Chat",
  "Close the chat list": "Chiudi l'elenco delle chat",
  "Search conversations": "Cerca nelle conversazioni",
  "Chats and menu": "Chat e menu",
  "Node and model details": "Dettagli del nodo e dei modelli",
  "Resize chat and Canvas": "Ridimensiona chat e tela",
  "Drag or use the arrow keys · double click to reset": "Trascina o usa le frecce · doppio clic per ripristinare",
  "Close the Canvas": "Chiudi la tela",
  "Canvas, 1 result": "Tela, 1 risultato",
  "Casual shows the essentials; Pro adds telemetry, the mesh and advanced tools. The time, node and model of each answer stay under it in both.":
    "Casual mostra l'essenziale; Pro aggiunge telemetria, mesh e strumenti avanzati. Ora, nodo e modello di ogni risposta restano sotto la risposta in entrambi.",
  "Node not reachable": "Nodo non raggiungibile",
  "Connecting to the node…": "Connessione al nodo…",
  "1 model ready": "1 modello pronto",
  "Demo mode: simulated answers": "Modalità demo: risposte simulate",
  "demo": "demo",
  "No models ready": "Nessun modello pronto",
  "no models": "nessun modello",
  "Answer ready": "Risposta pronta",
  "Export chat as Markdown": "Esporta la chat in Markdown",
  "Demo mode": "Modalità demo",
  ": simulated answers.": ": risposte simulate.",
  "Use the real models": "Usa i modelli veri",
  "Restart with `localmesh serve --real` (or open the `localmesh app`) to answer with the models on this computer.":
    "Riavvia con `localmesh serve --real` (o apri `localmesh app`) per rispondere con i modelli di questo computer.",
  "First run": "Primo avvio",
  ": the engine and the models are not installed yet.": ": motore e modelli non sono ancora installati.",
  "Set up": "Configura",
  "No models yet": "Nessun modello",
  ": download them to start chatting.": ": scaricali per iniziare a chattare.",
  // ---- 2026-12-13: paginated Library, media on demand, protect from rotation (#140)
  "Filter by kind": "Filtra per tipo",
  "Load more": "Carica altri",
  "Could not load the library.": "Impossibile caricare la libreria.",
  "The library is over its limit. Protected items are never removed; the oldest unprotected items are removed when the next new result is saved. Delete or unprotect items to free space.":
    "La libreria ha superato il limite. Gli elementi protetti non vengono mai rimossi; quelli non protetti più vecchi vengono rimossi al salvataggio del prossimo nuovo risultato. Elimina o togli la protezione a qualche elemento per liberare spazio.",
  "No longer protected. The library is over its limit: this item may be removed when the next new result is saved.":
    "Non più protetto. La libreria ha superato il limite: questo elemento potrebbe essere rimosso al salvataggio del prossimo nuovo risultato.",
  "Open": "Apri",
  "Could not delete the item:": "Impossibile eliminare l'elemento:",
  "Protected from rotation": "Protetto dalla rotazione",
  "Protect": "Proteggi",
  "Unprotect": "Togli protezione",
  "A protected item is never removed to make room": "Un elemento protetto non viene mai rimosso per fare spazio",
  "Protected: it will not be removed to make room": "Protetto: non verrà rimosso per fare spazio",
  "No longer protected": "Non più protetto",
  "Could not change the protection:": "Impossibile cambiare la protezione:",
  "Play video": "Riproduci video",
  "Play audio": "Riproduci audio",
  "Could not load the file. Try again": "Impossibile caricare il file. Riprova",
  // ---- 2026-12-13: chat search, pin, archive (#138, #139)
  "Search failed:": "Ricerca non riuscita:",
  "No chats match your search.": "Nessuna chat corrisponde alla ricerca.",
  "Archived": "Archiviate",
  "No archived chats.": "Nessuna chat archiviata.",
  "Chat options": "Opzioni della chat",
  "Chat title": "Titolo della chat",
  "Rename": "Rinomina",
  "Pin": "Fissa in alto",
  "Unpin": "Togli dall'alto",
  "Pinned": "Fissata in alto",
  "Archive": "Archivia",
  "Unarchive": "Togli dall'archivio",
  "Chat renamed": "Chat rinominata",
  "Chat pinned": "Chat fissata in alto",
  "Chat unpinned": "Chat non più fissata in alto",
  "Chat archived": "Chat archiviata",
  "Chat moved back to the list": "Chat riportata nell'elenco",
  "Could not update the chat:": "Impossibile aggiornare la chat:",
  "This chat no longer exists.": "Questa chat non esiste più.",
  // ---- 2026-12-13: visible destinations (#134): nothing leaves the user's devices without saying so
  "Local dictation is not available on this node (no speech server).":
    "La dettatura locale non è disponibile su questo nodo (nessun server vocale).",
  "Local dictation is not available on this node (no speech server). Use this browser's speech recognition instead? It may send your voice to an external service (for example Google).":
    "La dettatura locale non è disponibile su questo nodo (nessun server vocale). Usare invece il riconoscimento vocale del browser? Potrebbe inviare la tua voce a un servizio esterno (per esempio Google).",
  "Dictation off: nothing was recorded.": "Dettatura non attiva: non è stato registrato nulla.",
  "Privacy": "Privacy",
  "Browser dictation (may use an external service)": "Dettatura del browser (può usare un servizio esterno)",
  "Used only when this node has no local speech service. The browser may send your voice to its vendor (Chrome sends it to Google). Off: dictation asks again before using it.": "Usata solo quando questo nodo non ha un servizio vocale locale. Il browser può inviare la tua voce al suo produttore (Chrome la invia a Google). Disattivata: la dettatura chiede di nuovo prima di usarla.",
  "Browser dictation allowed: your voice may go to an external service.": "Dettatura del browser consentita: la tua voce può andare a un servizio esterno.",
  "Browser dictation off: dictation will ask again.": "Dettatura del browser disattivata: la dettatura chiederà di nuovo.",
  "Browser dictation: your voice may go to an external service.": "Dettatura del browser: la tua voce potrebbe andare a un servizio esterno.",
  // ---- 2026-12-13: no silent failures (#135)
  "Stopping…": "Arresto in corso…",
  "Could not stop the job:": "Impossibile fermare il lavoro:",
  "The lyrics could not be written: composed as an instrumental": "Non è stato possibile scrivere il testo: composto come brano strumentale",
  // ---- 2026-12-13: the chat's own model (#149); the node default stays in Settings
  "Default for this node:": "Predefinito di questo nodo:",
  "Default chat model for this node": "Modello di chat predefinito di questo nodo",
  "Also used by IDEs and the API, and by chats on Auto. Each chat can choose its own model in the composer: while a chat answers on an alternate model, IDE and API requests wait for it or get a 503 (GPU busy). Requests with images stay on the main model. After a quiet minute or so the GPU goes back to the main model, and the next switch takes about a minute.":
    "Usato anche da IDE e API e dalle chat su Auto. Ogni chat può scegliere il proprio modello nel compositore: mentre una chat risponde con un modello alternativo, le richieste di IDE e API aspettano o ricevono un 503 (GPU occupata). Le richieste con immagini restano sul modello principale. Dopo circa un minuto di inattività la GPU torna al modello principale, e il cambio successivo richiede circa un minuto.",
  "This node now defaults to the alternate model": "Ora questo nodo usa come predefinito il modello alternativo",
  "This node now defaults to the main model": "Ora questo nodo usa come predefinito il modello principale",
  "Node default": "Predefinito del nodo",
  "Not available: answers use Auto": "Non disponibile: le risposte usano Auto",
  // ---- 2026-12-07: chat model variant (Models tab)
  "Main model": "Modello principale",
  "Alternate model": "Modello alternativo",
  "Could not change the chat model:": "Impossibile cambiare il modello di chat:",
  // ---- 2026-12-06: leftovers found by scripts/i18n_check.mjs (run in CI)
  "7 days": "7 giorni",
  "Voice conversation": "Conversazione a voce",
  "Answer": "Risposta",
  "Voice only": "Solo voce",
  "The character's face could not be loaded:": "Impossibile caricare il volto del personaggio:",
  "Hands-free: talk without pressing": "Mani libere: parla senza premere",
  "This browser does not let the page use the microphone. Open LocalMesh over HTTPS in Chrome or Samsung Internet (not inside another app).":
    "Questo browser non concede il microfono alla pagina. Apri LocalMesh in HTTPS con Chrome o Samsung Internet (non dentro un'altra app).",
  "Listening… talk whenever you want": "Ti ascolto… parla quando vuoi",
  "Talk and listen: the answer is spoken sentence by sentence": "Parla e ascolta: la risposta viene detta frase per frase",
  "Talk": "Parla",
  "Stop the answer": "Ferma la risposta",
  "Hold the button and talk": "Tieni premuto il pulsante e parla",
  "Hold while you talk, or tap once to start and once more to send.": "Tieni premuto mentre parli, oppure tocca una volta per iniziare e un'altra per inviare.",
  "Listening…": "Ti ascolto…",
  "Transcribing…": "Trascrivo…",
  "Thinking…": "Sto pensando…",
  "Speaking… press to interrupt": "Sto parlando… premi per interrompere",
  "I did not hear anything. Try again.": "Non ho sentito niente. Riprova.",
  "Voice turn failed:": "Turno vocale non riuscito:",
  "The voice is not available: the answer is shown as text.": "La voce non è disponibile: la risposta è mostrata come testo.",
  "Actions": "Azioni",
  "Recent chats": "Chat recenti",
  "Go to": "Vai a",
  "Search: new chat, settings, library, a chat…": "Cerca: nuova chat, impostazioni, libreria, una chat…",
  "Nothing found": "Nessun risultato",
  "Search and go (Ctrl+K)": "Cerca e vai (Ctrl+K)",
  "Search and go": "Cerca e vai",
  "Conversation memory": "Memoria della conversazione",
  "Conversation memory used. Past the limit, older turns are summarized automatically.":
    "Memoria della conversazione usata. Oltre il limite, i turni più vecchi vengono riassunti automaticamente.",
  "The app is incomplete: the answer stopped before the end of the file. Press Regenerate.":
    "L'app è incompleta: la risposta si è fermata prima della fine del file. Premi Rigenera.",
  "30 days": "30 giorni",
  "Active": "In uso",
  "Unused / Legacy": "Inutilizzato / obsoleto",
  "No LAN peers found. Make sure the remote node runs with": "Nessun peer trovato in LAN. Controlla che il nodo remoto sia avviato con",
  "On the other device: Mesh → enter this node's URL + PIN → Add Peer.": "Sull'altro dispositivo: Mesh → inserisci l'URL e il PIN di questo nodo → Aggiungi peer.",
  "Could not load WebGPU model on this device.": "Impossibile caricare il modello WebGPU su questo dispositivo.",
  "Loading GLB...": "Carico il GLB...",
  "Auto-Spin": "Rotazione automatica",
  "No artifacts in this session yet. Attach a file or ask for charts, code, or mini-apps!":
    "Ancora nessun elemento in questa sessione. Allega un file o chiedi grafici, codice o mini-app!",
  // ---- Phase C (2026-12-05): strings the UI audit found still in English
  "Ask anything or drop a CSV, Excel, PDF or code file.": "Chiedi qualsiasi cosa o trascina un file CSV, Excel, PDF o di codice.",
  "LocalMesh routes to the right specialist for your hardware, runs calculations and charts locally, and opens results in the Canvas on the right.":
    "LocalMesh sceglie lo specialista giusto per il tuo hardware, fa calcoli e grafici in locale e apre i risultati nella Tela a destra.",
  "Give a task on a project folder of this machine (\"add X\", \"fix the failing test\").":
    "Dai un compito su una cartella di progetto di questa macchina (\"aggiungi X\", \"sistema il test che fallisce\").",
  "The agent works on a copy: it reads and edits files and runs tests in a sandbox without network, then shows the changes.":
    "L'agente lavora su una copia: legge e modifica i file ed esegue i test in una sandbox senza rete, poi mostra le modifiche.",
  "Your folder changes only when you press Apply to my folder.": "La tua cartella cambia solo quando premi Applica alla mia cartella.",
  "Apply": "Applica",
  "Models": "Modelli",
  "This computer": "Questo computer",
  "Network and devices": "Rete e dispositivi",
  "Appearance and preferences": "Aspetto e preferenze",
  "Tools": "Strumenti",
  "Connect apps and IDEs": "Collega app e IDE",
  "Settings sections": "Sezioni delle impostazioni",
  "Or scan it with the device's camera.": "Oppure inquadralo con la fotocamera del dispositivo.",
  "Activity": "Attività",
  "Library": "Libreria",
  "Activity and Library": "Attività e Libreria",
  "Could not load the activity.": "Impossibile caricare le attività.",
  "GPU": "GPU",
  "free": "libera",
  "held by another program": "occupata da un altro programma",
  "Nothing running. Images, videos, music, printable parts and agent runs appear here.": "Niente in corso. Qui compaiono immagini, video, musica, pezzi stampabili e lavori dell'agente.",
  "Running": "In corso",
  "Queued": "In coda",
  "Done": "Fatto",
  "Failed": "Non riuscito",
  "Cancelled": "Fermato",
  "Applied": "Applicato",
  "Open chat": "Apri la chat",
  "The chat of this item no longer exists": "La chat di questo elemento non esiste più",
  "Chat deleted": "Chat eliminata",
  "All": "Tutto",
  "Images": "Immagini",
  "Videos": "Video",
  "Printable parts": "Pezzi stampabili",
  "Nothing here yet. Images, videos, music and printable parts you create are kept here.": "Ancora niente. Qui restano le immagini, i video, la musica e i pezzi stampabili che crei.",
  "Delete": "Elimina",
  "Delete this item from the library?": "Eliminare questo elemento dalla libreria?",
  "Deleted": "Eliminato",
  "Size": "Dimensioni",
  "A new version of LocalMesh is ready.": "È pronta una nuova versione di LocalMesh.",
  "Reload": "Ricarica",
  "Wireframe": "Fil di ferro",
  "Copy failed": "Copia non riuscita",
  "words": "parole",
  "Drag to orbit · Scroll / pinch to zoom": "Trascina per ruotare · Rotellina / pizzica per lo zoom",
  "Budget": "Budget",
  "Live Throughput": "Velocità in tempo reale",
  "Mode": "Modalità",
  "Simulated": "Simulato",
  "Swap:": "Cambio modello:",
  "Gen:": "Gen.:",
  "Combined RAM:": "RAM totale:",
  "Combined VRAM:": "VRAM totale:",
  "Loaded in local VRAM:": "Caricati nella VRAM locale:",
  "Mesh memory:": "Memoria della rete:",
  "Click": "Clicca",
  "copy": "copia",
  "local": "locale",
  "[local]": "[locale]",
  "Single-Node Auto-Tuned": "Nodo singolo, regolato in automatico",
  "Up to date (audit)": "Aggiornato (verifica)",
  "HTML Mini-App (Live Preview)": "Mini-app HTML (anteprima dal vivo)",
  "LocalMesh Network Topology": "Topologia della rete LocalMesh",
  "Off (build llama.cpp with GGML_RPC=ON)": "Spento (serve llama.cpp compilato con GGML_RPC=ON)",
  "or add a Tailscale / Ollama / PAIR peer URL below.": "oppure aggiungi qui sotto l'indirizzo di un peer Tailscale / Ollama / PAIR.",
  "Auto-tuned for fast local responses on this device. Connect a stronger GPU desktop via Scan LAN / Tailscale to offload heavy coding and reasoning to 27B+ models.":
    "Regolato per risposte locali veloci su questo dispositivo. Collega un PC con una GPU più potente (Cerca in LAN / Tailscale) per affidargli codice e ragionamenti pesanti con modelli da 27B in su.",
  // ---- Code agent (renamed from "Project agent", D9: "project" means one thing only)
  "Code agent": "Agente sul codice",
  "File the result in": "Archivia il risultato in",
  "File in the project": "Archivia nel progetto",
  "Could not file the result:": "Impossibile archiviare il risultato:",
  "Result filed in": "Risultato archiviato in",
  "modified": "modificato",
  "added": "aggiunto",
  "deleted": "eliminato",
  // ---- Project home: media, results, variants (#152 step 4)
  "Media": "Media",
  "Results": "Risultati",
  "Project sections": "Sezioni del progetto",
  "Project summary": "Riepilogo del progetto",
  "Could not load the media:": "Impossibile caricare i media:",
  "No media yet": "Nessun media ancora",
  "Images, videos, music and parts made in this project's chats appear here. Add others from the Library with “Add to project”.":
    "Qui compaiono immagini, video, musica e pezzi creati nelle chat del progetto. Aggiungi gli altri dalla Libreria con «Aggiungi al progetto».",
  "Added to the project": "Aggiunto al progetto",
  "Remove from the project": "Togli dal progetto",
  "Removed from": "Tolto da",
  "Could not remove it:": "Impossibile toglierlo:",
  "1 file changed": "1 file modificato",
  "New code agent run": "Nuova esecuzione dell'agente sul codice",
  "Could not load the results:": "Impossibile caricare i risultati:",
  "No results yet": "Nessun risultato ancora",
  "Canvas work made in this project's chats and the code agent runs filed here appear here.":
    "Qui compaiono i lavori della Tela fatti nelle chat del progetto e le esecuzioni dell'agente sul codice archiviate qui.",
  "Untitled": "Senza titolo",
  "In the chat": "Nella chat",
  "Open the chat of": "Apri la chat di",
  "diff cut here": "differenze troncate qui",
  "Make a variant": "Crea una variante",
  "variant": "variante",
  "Variant created:": "Variante creata:",
  "Could not make the variant:": "Impossibile creare la variante:",
  "The chat's attached files are over 200 MB: too large to copy.": "I file allegati alla chat superano 200 MB: troppo grandi da copiare.",
  "Not enough space to copy the chat's attached files.": "Spazio insufficiente per copiare i file allegati alla chat.",
  "Add to project": "Aggiungi al progetto",
  "In": "In",
  "No projects yet. Create one from the Projects section.": "Nessun progetto ancora. Creane uno dalla sezione Progetti.",
  "Could not load the projects.": "Impossibile caricare i progetti.",
  "Added to": "Aggiunto a",
  "Could not add it to the project:": "Impossibile aggiungerlo al progetto:",
  "made in its chats": "creato nelle sue chat",
  "Project folder (e.g. ~/progetti/app)": "Cartella del progetto (es. ~/progetti/app)",
  "Project folder": "Cartella del progetto",
  "What should the agent do?": "Cosa deve fare l'agente?",
  "Task": "Compito",
  "Start": "Avvia",
  "Started": "Avviato",
  "Finished": "Finito",
  "Apply to my folder": "Applica alla mia cartella",
  "Discard": "Scarta",
  "Discarded": "Scartata",
  "No files changed": "Nessun file modificato",
  "Applied to your folder.": "Applicato alla tua cartella.",
  "Copy the changed files into your folder?": "Copiare i file modificati nella tua cartella?",
  "Not applied: these files changed in your folder after the agent started:": "Non applicato: questi file sono cambiati nella tua cartella dopo l'avvio dell'agente:",
  "Changes applied": "Modifiche applicate",
  // ---- Shell, sidebar, top bar
  "LocalMesh — Local AI Workspace": "LocalMesh — Spazio AI locale",
  "New chat": "Nuova chat",
  "Search conversations...": "Cerca nelle conversazioni...",
  "Conversation History": "Cronologia conversazioni",
  "Conversations": "Conversazioni",
  "No conversations yet.": "Nessuna conversazione.",
  "Toggle sidebar": "Mostra/nascondi barra laterale",
  "Toggle Light/Dark theme": "Tema chiaro/scuro",
  "Open System, Models, Diagnostics & Mesh": "Apri Sistema, Modelli, Diagnostica e Mesh",
  "Detecting...": "Rilevamento...",
  "● Detecting...": "● Rilevamento...",
  "Active execution device & model — click to switch node": "Dispositivo e modello in uso: tocca per cambiare nodo",
  "Experience Mode": "Modalità",
  "Clean everyday experience": "Esperienza semplice di tutti i giorni",
  "Power-user telemetry, Mesh topology, Deep Think, KB & overrides": "Telemetria avanzata, topologia Mesh, Deep Think, KB e override",
  "Canvas": "Tela",
  "Export": "Esporta",
  "Export conversation as Markdown": "Esporta la conversazione in Markdown",
  "Mobile Navigation": "Navigazione",
  "Chat": "Chat",
  "Mesh": "Mesh",
  "System": "Sistema",
  "Jump to bottom": "Vai in fondo",

  // ---- Welcome / empty state
  "Welcome to LocalMesh!": "Benvenuto in LocalMesh!",
  "1-Click Setup": "Configura in 1 clic",
  "Dismiss": "Chiudi",
  "● Runs on your devices · nothing leaves them unless you choose an external service":
    "● Funziona sui tuoi dispositivi · nulla esce, salvo un servizio esterno scelto da te",
  "Your local AI, simple and practical": "La tua AI locale, semplice e pratica",
  "Ask anything or drop a": "Chiedi qualsiasi cosa o trascina un file",
  "CSV, Excel, PDF, or code": "CSV, Excel, PDF o di codice",
  "file. LocalMesh routes to the right specialist for your hardware, runs calculations and charts locally, and opens results in the Canvas on the right.":
    ". LocalMesh sceglie lo specialista giusto per il tuo hardware, esegue calcoli e grafici in locale e apre i risultati nel Canvas a destra.",
  "HTML Mini-App": "Mini-app HTML",
  "Live interactive preview in the right Canvas": "Anteprima interattiva nel Canvas a destra",
  "Code + Explanation": "Codice + spiegazione",
  "Clean, verified Python script": "Script Python pulito e verificato",
  "AI Concepts": "Concetti di AI",
  "Accessible, well-structured overview": "Panoramica chiara e ben strutturata",
  "Demo mode: answers are simulated. Restart with `localmesh serve --real` (or `localmesh app`) to use your local models.":
    "Modalità demo: le risposte sono simulate. Riavvia con `localmesh serve --real` (o `localmesh app`) per usare i tuoi modelli locali.",
  "First run: open 'System & Models' or run `localmesh pull` to download the engine and models.":
    "Primo avvio: apri «Sistema e modelli» o esegui `localmesh pull` per scaricare motore e modelli.",
  "No models downloaded for this Tier yet: click here for 1-click specialist setup.":
    "Nessun modello scaricato per questo tier: tocca qui per configurarli in 1 clic.",

  // ---- Composer & tools
  "Ask anything...": "Chiedi qualsiasi cosa...",
  "Send": "Invia",
  "Attach file or image": "Allega file o immagine",
  "CSV, PDF, Image": "CSV, PDF, immagine",
  "Voice dictation": "Dettatura vocale",
  "On your model server": "Sul tuo server dei modelli",
  "Create video": "Crea video",
  "Turn the message into a short video clip (Wan 2.2 on the GPU node)": "Trasforma il messaggio in una breve clip video (Wan 2.2 sul nodo con la GPU)",
  "Video": "Video",
  "Video queued…": "Video in coda…",
  "Rendering the video": "Genero il video",
  "Preparing the GPU and loading the video model (a few minutes)…": "Preparo la GPU e carico il modello video (qualche minuto)…",
  "ready in": "pronto in",
  "Video not created:": "Video non creato:",
  "Create music": "Crea musica",
  "Turn the message into a song or an instrumental (ACE-Step on the GPU node)": "Trasforma il messaggio in una canzone o in un brano strumentale (ACE-Step sul nodo con la GPU)",
  "Music": "Musica",
  "Writing the lyrics…": "Scrivo il testo…",
  "Preparing the GPU and loading the music model…": "Preparo la GPU e carico il modello musicale…",
  "Composing the music…": "Compongo la musica…",
  "Music not created:": "Musica non creata:",
  "Instrumental": "Strumentale",
  "Lyrics": "Testo",
  "stopped": "fermata",
  "Printable part": "Pezzo stampabile",
  "Design a 3D-printable part (OpenSCAD, checked and exported as STL/3MF)": "Progetta un pezzo stampabile in 3D (OpenSCAD, controllato ed esportato in STL/3MF)",
  "3D print": "Stampa 3D",
  "Designing the part…": "Progetto il pezzo…",
  "Installing OpenSCAD on the server (15 MB, once)…": "Installo OpenSCAD sul server (15 MB, una volta sola)…",
  "Writing the OpenSCAD file": "Scrivo il file OpenSCAD",
  "Fixing what OpenSCAD reported": "Correggo quello che ha segnalato OpenSCAD",
  "Checking the size": "Controllo le misure",
  "Waiting for the GPU": "Aspetto la GPU",
  "round": "giro",
  "3D preview: drag to rotate": "Anteprima 3D: trascina per ruotare",
  "closed solid": "solido chiuso",
  "NOT closed": "NON chiuso",
  "fits a 220 mm bed": "entra in un piatto da 220 mm",
  "larger than a 220 mm bed": "più grande di un piatto da 220 mm",
  "Show the code": "Mostra il codice",
  "Download failed:": "Download non riuscito:",
  "Part not created:": "Pezzo non creato:",
  "Speed and health": "Velocità e stato",
  "Median speed of each model over time, errors, and slowdowns after an engine update.": "Velocità mediana di ogni modello nel tempo, errori e rallentamenti dopo un aggiornamento del motore.",
  "No speed measured in this period": "Nessuna velocità misurata in questo periodo",
  "runs": "esecuzioni",
  "errors": "errori",
  "Speed over time": "Velocità nel tempo",
  "peak": "picco",
  "now": "ora",
  "is slower since the engine changed": "è più lento da quando è cambiato il motore",
  "Nothing recorded in this period yet.": "Ancora nulla di registrato in questo periodo.",
  "first token": "primo token",
  "waiting": "di attesa",
  "Latest errors and notices": "Ultimi errori e avvisi",
  "Could not load the metrics:": "Impossibile caricare le metriche:",
  "Period": "Periodo",
  "Voice dictation (on the server)": "Dettatura vocale (sul server)",
  "Create image": "Crea immagine",
  "Turn the message into an image (FLUX on the GPU node)": "Trasforma il messaggio in un'immagine (FLUX sul nodo con la GPU)",
  "Image": "Immagine",
  "Creating the image… (the GPU may first need to switch from the chat model: up to a few minutes)": "Creo l'immagine… (prima la GPU potrebbe dover passare dal modello della chat: anche qualche minuto)",
  "Download": "Scarica",
  "Image not created:": "Immagine non creata:",
  "Could not read aloud:": "Lettura non riuscita:",
  "Microphone not available (the page needs HTTPS and permission)": "Microfono non disponibile (servono HTTPS e il permesso)",
  "Dictation failed:": "Dettatura non riuscita:",
  "Tools and modes": "Strumenti e modalità",
  "Tools, files & modes": "Strumenti, file e modalità",
  "Web Search": "Ricerca web",
  "Sends your question to DuckDuckGo, an external service, to search the web. Off by default: nothing leaves your devices unless you turn it on.":
    "Invia la tua domanda a DuckDuckGo, un servizio esterno, per cercare sul web. Disattivata di default: nulla esce dai tuoi dispositivi finché non la attivi.",
  "external service: DuckDuckGo": "servizio esterno: DuckDuckGo",
  "Deep Think": "Ragionamento profondo",
  "Deep Think allows longer reasoning chains (off = Fast mode)": "Permette ragionamenti più lunghi (spento = modalità veloce)",
  "Knowledge Base": "Knowledge Base",
  "Search your indexed local folders (manage them in System & Models → Knowledge Base)": "Cerca nelle cartelle locali indicizzate (gestiscile in Sistema e modelli → Knowledge Base)",
  "On-Device (WebGPU)": "Sul dispositivo (WebGPU)",
  "Run a compact AI model directly on this device via WebGPU (offline)": "Esegui un modello compatto direttamente su questo dispositivo con WebGPU (offline)",
  "Work mode": "Profilo di lavoro",
  "Developer": "Sviluppatore",
  "Writer": "Scrittore",
  "Data Analyst (Charts)": "Analista dati (grafici)",
  "Pipeline:": "Pipeline:",
  "Pipeline Override": "Forza pipeline",
  "Auto": "Auto",
  "Auto-Detect": "Rilevamento automatico",
  "Coder Only": "Solo coder",
  "Writer Only": "Solo scrittore",
  "Coder → Writer": "Coder → Scrittore",
  "Reasoner → Writer": "Ragionatore → Scrittore",
  "Reasoner → Coder → Writer": "Ragionatore → Coder → Scrittore",
  "AI Router (1.5B)": "Router AI (1,5B)",
  "Compact Context": "Compatta contesto",
  "Compact earlier turns": "Riassumi i turni precedenti",
  "Follow Mode": "Segui la risposta",

  // ---- Messages
  "You": "Tu",
  "Edit": "Modifica",
  " Edit": " Modifica",
  "Edit and resend": "Modifica e reinvia",
  "Delete chat": "Elimina chat",
  "Regenerate": "Rigenera",
  "Regenerate response": "Rigenera la risposta",
  "Speak": "Leggi",
  "Mute": "Silenzia",
  "Read response aloud": "Leggi ad alta voce",
  "Copy": "Copia",
  "Copy response": "Copia la risposta",
  "Copied ✓": "Copiato ✓",
  "Copy failed": "Copia non riuscita",
  "Starting local AI team...": "Avvio del team AI locale...",
  "Selecting specialists...": "Scelta degli specialisti...",
  "Analyzing request...": "Analisi della richiesta...",
  "Writing and executing code...": "Scrittura ed esecuzione del codice...",
  "Drafting response...": "Stesura della risposta...",
  "Compacting context...": "Compattazione del contesto...",
  "Inspecting image...": "Analisi dell'immagine...",
  "Cancelled by user": "Annullato dall'utente",
  "Stopped": "Interrotto",
  "Request failed": "Richiesta non riuscita",
  "Completed (reconnected)": "Completato (riconnesso)",
  "Recovered from server": "Recuperato dal server",
  "Thought process": "Ragionamento",
  "Context Handoff between specialists": "Passaggio di contesto tra specialisti",
  "Stop": "Stop",

  // ---- Canvas
  "Artifacts Canvas": "Canvas degli artefatti",
  "Preview": "Anteprima",
  "Source": "Sorgente",
  "Close": "Chiudi",
  "Close (Esc)": "Chiudi (Esc)",
  "Open in new tab": "Apri in una nuova scheda",
  "Open Diagram": "Apri diagramma",
  "▶ Open Diagram": "▶ Apri diagramma",
  "▶ Run in Blender (3D)": "▶ Esegui in Blender (3D)",
  "Rendering in Blender...": "Rendering in Blender...",
  "Interactive Diagram (Mermaid)": "Diagramma interattivo (Mermaid)",
  "Interactive · Drag & Zoom": "Interattivo · Trascina e zooma",
  "Rendering...": "Rendering...",
  "Reset": "Reimposta",
  "Export SVG": "Esporta SVG",
  "Fallback (syntax or offline)": "Testo semplice (errore di sintassi)",
  "Blender finished without 3D output": "Blender ha terminato senza output 3D",

  // ---- Control Center
  "System & Models": "Sistema e modelli",
  "System and Models": "Sistema e modelli",
  "LocalMesh Control Center": "Centro di controllo LocalMesh",
  "Telemetry Details": "Dettagli telemetria",
  "Specialists & Downloads": "Specialisti e download",
  "Live Diagnostics & VRAM": "Diagnostica e VRAM",
  "Mesh Network (Tailscale)": "Rete Mesh (Tailscale)",
  "Connect Apps & IDEs": "Collega app e IDE",
  "Settings": "Impostazioni",
  "Hardware Tier:": "Tier hardware:",
  "Context Window:": "Finestra di contesto:",
  "Tier 0 · Ultra-Light (4 GB)": "Tier 0 · Ultraleggero (4 GB)",
  "Tier 1 · Consumer (8 GB)": "Tier 1 · Consumer (8 GB)",
  "Tier 2 · Prosumer (18 GB+)": "Tier 2 · Prosumer (18 GB+)",
  "Tier 3 · Cluster / 70B+ (48 GB+)": "Tier 3 · Cluster / 70B+ (48 GB+)",
  "Compact (8K · faster, less VRAM)": "Compatto (8K · più veloce, meno VRAM)",
  "Auto by Tier (balanced)": "Automatico per tier (bilanciato)",
  "Extended (up to 128K on Tier 2 · long docs & chats)": "Esteso (fino a 128K su Tier 2 · documenti e chat lunghe)",
  "GPU busy with other apps": "GPU occupata da altre app",
  "Search by meaning: off (download the Qwen3 Embedding model in System → Models).": "Ricerca per significato: spenta (scarica il modello Qwen3 Embedding in Sistema → Modelli).",
  "Search by meaning: on.": "Ricerca per significato: attiva.",
  "Prepare the rest": "Prepara il resto",
  "Devices and access": "Dispositivi e accesso",
  "Give each phone, computer or app its own access link: if one is lost, revoke it alone and the others keep working.": "Dai a ogni telefono, computer o app il suo link di accesso: se ne perdi uno, lo revochi da solo e gli altri continuano a funzionare.",
  "Device name, e.g. Phone": "Nome del dispositivo, es. Telefono",
  "Device name": "Nome del dispositivo",
  "Create access link": "Crea link di accesso",
  "Revoke": "Revoca",
  "last used": "ultimo uso",
  "never used": "mai usato",
  "Revoke this device? Its link stops working at once.": "Revocare questo dispositivo? Il suo link smette subito di funzionare.",
  "Could not revoke the device": "Impossibile revocare il dispositivo",
  "Open this link on the device. It is shown only now.": "Apri questo link sul dispositivo. Viene mostrato solo ora.",
  "Link copied": "Link copiato",
  "Select the link and copy it": "Seleziona il link e copialo",
  "Add a model from Hugging Face": "Aggiungi un modello da Hugging Face",
  "owner/repository or a link to a .gguf file": "proprietario/repository oppure il link a un file .gguf",
  "Hugging Face repository or file link": "Repository di Hugging Face o link al file",
  "Find files": "Cerca i file",
  "Add model": "Aggiungi modello",
  "Looking at the repository...": "Leggo il repository...",
  "This repository has no GGUF model files.": "Questo repository non contiene modelli GGUF.",
  "None of these files fits the memory free now: a model you add would run slowly or not load.": "Nessuno di questi file entra nella memoria libera adesso: un modello aggiunto sarebbe lento o non si caricherebbe.",
  "does not fit the memory free now": "non entra nella memoria libera adesso",
  "· does not fit the memory free now": "· non entra nella memoria libera adesso",
  "Choose a file and at least one role": "Scegli un file e almeno un ruolo",
  "Model added: download it from the list below": "Modello aggiunto: scaricalo dalla lista qui sotto",
  "That model is already in the list": "Quel modello è già nella lista",
  "Could not remove the model": "Impossibile rimuovere il modello",
  "Remove from the list (the file stays on disk)": "Rimuovi dalla lista (il file resta sul disco)",
  "Measure models": "Misura i modelli",
  "Run code tasks and speed tests on the models this device uses": "Esegue compiti di codice e prove di velocità sui modelli usati da questo dispositivo",
  "Measurement finished": "Misura completata",
  "GPU in use by another job: chat waits for it": "GPU in uso da un altro lavoro: la chat aspetta che finisca",
  "GPU free: the model service is not running": "GPU libera: il servizio del modello non è in esecuzione",
  "Fix it": "Correggi",
  "Waiting for the GPU: another job is using it, the answer starts as soon as it is free...":
    "In attesa della GPU: la sta usando un altro lavoro, la risposta parte appena si libera...",
  "Waiting in line: the model is answering another request...": "In coda: il modello sta rispondendo a un'altra richiesta...",
  "Testing the app in a browser...": "Provo l'app in un browser...",
  "The app crashed in the test: fixing it...": "L'app si è bloccata nella prova: la faccio correggere...",
  "line": "riga",
  "Detect GPU again": "Rileva di nuovo la GPU",
  "The GPU is still busy": "La GPU è ancora occupata",
  "Older upload than the tested version: delete it and download again.": "Versione più vecchia di quella testata: eliminala e scaricala di nuovo.",
  "Import Local": "Importa locali",
  "Link existing GGUFs from Ollama, LM Studio & HuggingFace cache (0 GB extra)": "Collega i GGUF già presenti in Ollama, LM Studio e cache HuggingFace (0 GB in più)",
  "Setup All": "Configura tutto",
  "Download All": "Scarica tutto",
  "Download all missing specialists for this tier": "Scarica tutti gli specialisti mancanti per questo tier",
  "Download": "Scarica",
  "Downloading...": "Download in corso...",
  "Shared download...": "Download condiviso...",
  "Retry": "Riprova",
  "Resume": "Riprendi",
  "Show progress": "Mostra avanzamento",
  "Cancel": "Annulla",
  "Ready": "Pronto",
  "● Ready": "● Pronto",
  "Not loaded": "Non caricato",
  "Local Disk Storage": "Spazio su disco",
  "0 GB used": "0 GB usati",
  "Clean Unused": "Pulisci inutilizzati",
  "No GGUF models downloaded on disk yet.": "Nessun modello GGUF scaricato su disco.",
  "Update Engine": "Aggiorna motore",
  "Download latest prebuilt llama.cpp runtime": "Scarica l'ultima versione precompilata di llama.cpp",
  "Check Updates": "Cerca aggiornamenti",
  "Check and install LocalMesh updates from GitHub": "Cerca e installa aggiornamenti di LocalMesh da GitHub",
  "Free VRAM": "Libera VRAM",
  "Detected Specs & Live Telemetry": "Specifiche rilevate e telemetria",
  "On-Device WebGPU (Phone Offline Mode)": "WebGPU sul dispositivo (modalità offline del telefono)",
  "Run directly on your phone GPU (Adreno / Apple / Desktop WebGPU) even without Tailscale or internet.":
    "Esegui direttamente sulla GPU del telefono (Adreno / Apple / WebGPU desktop) anche senza Tailscale o internet.",
  "Load to Device": "Carica sul dispositivo",
  "Loading...": "Caricamento...",
  "Loading…": "Caricamento…",
  "Load failed": "Caricamento non riuscito",
  "Off": "Spento",

  // ---- Settings tab
  "Appearance": "Aspetto",
  "Language": "Lingua",
  "Automatic (browser)": "Automatica (browser)",
  "Theme": "Tema",
  "Same as system": "Come il sistema",
  "Dark": "Scuro",
  "Light": "Chiaro",
  "Interface": "Interfaccia",
  "Casual (essentials)": "Casual (essenziale)",
  "Pro (advanced)": "Pro (avanzata)",
  "Automatic": "Automatica",
  "Telemetry details (tok/s, swap, VRAM, hand-off)": "Dettagli di telemetria (tok/s, swap, VRAM, hand-off)",
  "How answers are produced": "Come vengono prodotte le risposte",
  "Defaults are fine for most people. These choices are remembered.": "Le impostazioni predefinite vanno bene per quasi tutti. Queste scelte vengono ricordate.",
  "Pipeline": "Pipeline",
  "Use the AI router model (more accurate routing, slower)": "Usa il modello router AI (instradamento più preciso, più lento)",
  "Where to run (this device, a mesh node, or automatic)": "Dove eseguire (questo dispositivo, un nodo mesh o automatico)",
  "Execution target ›": "Destinazione di esecuzione ›",
  "Pro Mode: full telemetry & controls": "Modalità Pro: telemetria e controlli completi",
  "Casual Mode: clean workspace": "Modalità Casual: area di lavoro pulita",
  "Telemetry details ON (tok/s, swap, VRAM, handoff)": "Dettagli di telemetria ATTIVI (tok/s, swap, VRAM, hand-off)",
  "Telemetry details OFF": "Dettagli di telemetria DISATTIVATI",

  // ---- Example prompts (sent in the UI language)
  "Create an interactive Pomodoro timer with a sleek dark UI in a single compact HTML/CSS/JS file (under 180 lines)":
    "Crea un timer Pomodoro interattivo con un'interfaccia scura ed elegante in un unico file HTML/CSS/JS compatto (meno di 180 righe)",
  "Write a Python function that reads a CSV file and computes per-column averages, then explain it clearly":
    "Scrivi una funzione Python che legge un file CSV e calcola la media di ogni colonna, poi spiegala in modo chiaro",
  "Explain clearly how LLM quantization works and why it lets open-weight models run on consumer PCs":
    "Spiega in modo chiaro come funziona la quantizzazione degli LLM e perché permette di usare modelli open-weight sui PC di casa",

  // ---- First-run wizard
  "Set up LocalMesh": "Configura LocalMesh",
  "Your hardware": "Il tuo hardware",
  "Install": "Installa",
  "LocalMesh picked the best models for this machine. They run on your hardware; the models are downloaded once, and nothing else leaves your devices unless you choose an external service.":
    "LocalMesh ha scelto i modelli migliori per questa macchina. Girano sul tuo hardware: i modelli si scaricano una volta, e nient'altro lascia i tuoi dispositivi se non scegli un servizio esterno.",
  "No dedicated GPU (CPU / unified memory)": "Nessuna GPU dedicata (CPU / memoria unificata)",
  "Graphics": "Grafica",
  "Memory": "Memoria",
  "Profile": "Profilo",
  "Engine": "Motore",
  "Installed": "Installato",
  "To install (~50-200 MB)": "Da installare (~50-200 MB)",
  "Already installed": "Già installato",
  "optional": "facoltativo",
  "coder": "programmazione",
  "reasoner": "ragionamento",
  "writer": "scrittura",
  "vision": "immagini",
  "summarizer": "riassunti",
  "router": "instradamento",
  "To download": "Da scaricare",
  "free disk": "spazio libero",
  "Not enough disk space": "Spazio su disco insufficiente",
  "Nothing to install": "Niente da installare",
  "I already have models in Ollama / LM Studio: use them (0 GB)": "Ho già modelli in Ollama / LM Studio: usa quelli (0 GB)",
  "Looking for local models...": "Ricerca dei modelli locali...",
  "Not now": "Non ora",
  "Inference engine (llama.cpp)": "Motore di inferenza (llama.cpp)",
  "Downloading. You can close this window: downloads continue in the background and resume if interrupted.":
    "Download in corso. Puoi chiudere questa finestra: i download continuano in background e riprendono se interrotti.",
  "Waiting": "In attesa",
  "Pause": "Pausa",
  "Continue": "Continua",
  "Installing...": "Installazione...",
  "Starting...": "Avvio...",
  "Error": "Errore",
  "left": "rimanenti",
  "Paused — resumes from where it stopped": "In pausa: riprende da dove si è fermato",
  "Downloads continue in the background — see System & Models.": "I download continuano in background: vedi Sistema e modelli.",
  "LocalMesh is ready": "LocalMesh è pronto",
  "Try one of these, or just type your question.": "Prova uno di questi esempi, o scrivi semplicemente la tua domanda.",
  "Create a snake game in HTML": "Crea un gioco snake in HTML",
  "Explain how photosynthesis works, simply": "Spiegami in modo semplice come funziona la fotosintesi",
  "Write a Python script that reads a CSV and makes a chart": "Scrivi uno script Python che legge un CSV e crea un grafico",
  "Start chatting": "Inizia a chattare",

  // ---- Mesh
  "Execution Target:": "Dove eseguire:",
  "Choose whether to auto-route to the best mesh node, stay local, or force a specific peer":
    "Scegli se usare automaticamente il nodo migliore, restare in locale o forzare un peer specifico",
  "Auto (Best in Mesh)": "Automatico (il migliore della mesh)",
  "This Device Only (Local)": "Solo questo dispositivo (locale)",
  "Scan LAN / Tailscale": "Cerca in LAN / Tailscale",
  "Scan LAN": "Cerca in LAN",
  "Scanning...": "Ricerca in corso...",
  "Pair PIN": "PIN di abbinamento",
  "Add peer URL (e.g. http://100.x.y.z:8000)": "URL del peer (es. http://100.x.y.z:8000)",
  "Peer URL": "URL del peer",
  "PIN (opt.)": "PIN (facolt.)",
  "Pairing PIN shown on the remote node": "PIN mostrato sul nodo remoto",
  "6-digit PIN from the remote node's Pair PIN button: pairs securely and stores its access token":
    "PIN a 6 cifre dal pulsante «PIN di abbinamento» del nodo remoto: abbina in modo sicuro e salva il suo token",
  "Model name (e.g. qwen3:8b)": "Nome del modello (es. qwen3:8b)",
  "Model name served by this OpenAI-compatible peer": "Nome del modello servito da questo peer OpenAI-compatibile",
  "API key (optional)": "Chiave API (facoltativa)",
  "API key for this peer": "Chiave API per questo peer",
  "Add Peer": "Aggiungi peer",
  "Connect": "Collega",
  "OpenAI / Ollama / PAIR": "OpenAI / Ollama / PAIR",
  "LAN VRAM Pooling (llama.cpp RPC · Optional)": "Unione VRAM in LAN (llama.cpp RPC · facoltativo)",
  "Pool VRAM across wired LAN PCs running": "Unisci la VRAM di più PC in LAN cablata che eseguono",
  "to load larger single models (70B+). Trusted Ethernet LAN only.": "per caricare modelli più grandi (70B+). Solo su LAN Ethernet fidata.",
  "Comma-separated workers (e.g. 192.168.1.50:50052)": "Worker separati da virgola (es. 192.168.1.50:50052)",
  "Save RPC": "Salva RPC",
  "Single-node mode active.": "Modalità a nodo singolo attiva.",
  "No Peer Linked": "Nessun peer collegato",
  "Scan LAN or Add URL": "Cerca in LAN o aggiungi URL",
  "This Device": "Questo dispositivo",
  "Idle (0 loaded)": "Inattivo (0 caricati)",
  "○ Offline": "○ Offline",
  "● Local": "● Locale",
  "Entire Mesh Hardware Telemetry": "Telemetria hardware di tutta la mesh",
  "CPU / Unified Memory": "CPU / memoria unificata",
  "Unified / Host": "Unificata / host",
  "Active GPU": "GPU attiva",
  "CPU Load": "Carico CPU",
  "System RAM": "RAM di sistema",
  "GPU VRAM": "VRAM GPU",
  "GPU Compute": "Calcolo GPU",
  "No models currently pinned in local VRAM (lazy-loads on first prompt).": "Nessun modello in VRAM locale (viene caricato al primo messaggio).",

  // ---- Knowledge Base
  "Index folder": "Indicizza cartella",
  "Indexing…": "Indicizzazione…",
  "Folder path on this machine (e.g. ~/Documents/progetti)": "Percorso di una cartella su questa macchina (es. ~/Documenti/progetti)",
  "Folder to index": "Cartella da indicizzare",
  "Clear Knowledge Base": "Svuota Knowledge Base",
  "Empty — index a folder to get started.": "Vuota: indicizza una cartella per iniziare.",
  "Index local folders (Markdown, text, code, CSV, PDF, Excel) into an on-disk search index. Turn on":
    "Indicizza cartelle locali (Markdown, testo, codice, CSV, PDF, Excel) in un indice di ricerca su disco. Attiva",
  "in the composer's": "nel menu",
  "menu to let answers cite them. Nothing leaves this machine, and no VRAM is used.":
    "del composer per farle citare nelle risposte. Nulla lascia questa macchina e non si usa VRAM.",

  // ---- Connect apps
  "Use this LocalMesh node from": "Usa questo nodo LocalMesh da",
  ", or your phone: the answers are computed on your own devices.": "o dal telefono: le risposte vengono calcolate sui tuoi dispositivi.",
  "Claude Code (Anthropic Messages API)": "Claude Code (API Anthropic Messages)",
  "Cline / Continue / Cursor (OpenAI API)": "Cline / Continue / Cursor (API OpenAI)",
  "MCP Server (Claude Desktop / Agent Tools)": "Server MCP (Claude Desktop / strumenti per agenti)",
  "Mobile App (True HTTPS PWA via Tailscale Serve)": "App mobile (PWA HTTPS tramite Tailscale Serve)",
  "Local backend for Claude Code: tools, streaming and full history go to your local coder model. Agents send ~20K-token prompts — set Context to Extended (64K) first.":
    "Backend locale per Claude Code: strumenti, streaming e cronologia completa vanno al tuo modello coder locale. Gli agenti inviano prompt da ~20K token: imposta prima il Contesto su Esteso (64K).",
  "Use localmesh-coder for agents (tools + full history). localmesh-auto runs the multi-specialist pipeline for single questions.":
    "Usa localmesh-coder per gli agenti (strumenti + cronologia). localmesh-auto usa la pipeline multi-specialista per domande singole.",
  "Expose LocalMesh specialists and local Knowledge Base as MCP tools": "Espone gli specialisti di LocalMesh e la Knowledge Base locale come strumenti MCP",
  "Android Chrome & iOS Safari require HTTPS for Install App (PWA). Run once on your PC, then open the https://...ts.net URL on your phone:":
    "Chrome su Android e Safari su iOS richiedono HTTPS per installare l'app (PWA). Eseguilo una volta sul PC, poi apri l'URL https://...ts.net sul telefono:",
  "Configuration copied to clipboard": "Configurazione copiata",

  // ---- Toasts & dialogs
  "Response copied": "Risposta copiata",
  "Regeneration did not finish: the previous answer is kept": "Rigenerazione non completata: la risposta precedente resta",
  "Answer ready, but it could not be saved in the chat. Copy it if you need it.": "Risposta pronta, ma non è stato possibile salvarla nella chat. Copiala se ti serve.",
  "Code copied to clipboard": "Codice copiato",
  "Copy failed: clipboard unavailable": "Copia non riuscita: appunti non disponibili",
  "Generation stopped": "Generazione interrotta",
  "Started new chat": "Nuova chat avviata",
  "Chat deleted": "Chat eliminata",
  "Chat restored (files included)": "Chat ripristinata (file inclusi)",
  "Restored completed chat": "Chat completata ripristinata",
  "Response completed!": "Risposta completata!",
  "Background response completed!": "Risposta completata in background!",
  "An answer is still being generated — press Stop or wait for it to finish first.":
    "C'è ancora una risposta in corso: premi Stop o attendi che finisca.",
  "All specialists for this tier are already ready": "Tutti gli specialisti di questo tier sono già pronti",
  "All specialists ready!": "Tutti gli specialisti sono pronti!",
  "VRAM / RAM cleared": "VRAM / RAM liberate",
  "No messages to export yet": "Nessun messaggio da esportare",
  "Conversation exported as Markdown": "Conversazione esportata in Markdown",
  "Knowledge Base cleared": "Knowledge Base svuotata",
  "Remove every indexed document from the Knowledge Base? Your files are not touched.":
    "Rimuovere tutti i documenti indicizzati dalla Knowledge Base? I tuoi file non vengono toccati.",
  "Speech synthesis not supported in this browser": "Sintesi vocale non supportata da questo browser",
  "Voice dictation is not supported in this browser": "La dettatura vocale non è supportata da questo browser",
  "Voice dictation interrupted": "Dettatura vocale interrotta",
  "WebGPU not supported in this browser": "WebGPU non è supportato da questo browser",
  "Loading WebGPU model on this device...": "Caricamento del modello WebGPU sul dispositivo...",
  "Running 100% On-Device (WebGPU)...": "Esecuzione 100% sul dispositivo (WebGPU)...",
  "Downloading to device cache...": "Download nella cache del dispositivo...",
  "● Ready On-Device (Cached)": "● Pronto sul dispositivo (in cache)",
  "Downloading latest llama.cpp engine...": "Download dell'ultimo motore llama.cpp...",
  "Pulling latest LocalMesh update...": "Download dell'ultimo aggiornamento di LocalMesh...",
  "Updating app...": "Aggiornamento app...",
  "Updating...": "Aggiornamento...",
  "No new matching models found in Ollama / LM Studio / HF cache.": "Nessun nuovo modello compatibile trovato in Ollama / LM Studio / cache HF.",
  "Could not update RPC workers": "Impossibile aggiornare i worker RPC",
  "Unauthorized: missing or wrong access token.": "Non autorizzato: token di accesso mancante o errato.",
};

const IT_PATTERNS = [
  // export (#154)
  [/^(\d[\d.,]*) items$/, "$1 elementi"],
  [/^(\d[\d.,]*) agent results$/, "$1 risultati dell'agente"],
  [/^1 message in «(.+)» seems to contain a key$/, "1 messaggio in «$1» sembra contenere una chiave"],
  [/^(\d[\d.,]*) items seem to contain a key$/, "$1 elementi sembrano contenere una chiave"],
  // project sources (#153)
  [/^(\d[\d.,]*) sources$/, "$1 fonti"],
  [/^(\d[\d.,]*) ready$/, (m, n) => `${n} ${n === "1" ? "pronta" : "pronte"}`],
  [/^(\d[\d.,]*) partly read$/, "$1 in parte"],
  [/^(\d[\d.,]*) unreadable$/, (m, n) => `${n} non ${n === "1" ? "leggibile" : "leggibili"}`],
  [/^(\d[\d.,]*) reading$/, "$1 in corso"],
  [/^(\d[\d.,]*) not found$/, (m, n) => `${n} non ${n === "1" ? "trovata" : "trovate"}`],
  [/^Reading (\d+) files$/, "Lettura di $1 file"],
  [/^(\d+) sources added$/, "$1 fonti aggiunte"],
  [/^(\d+) files could not be read$/, "$1 file non sono leggibili"],
  [/^(\d[\d.,]*) passages$/, "$1 passaggi"],
  [/^(\d[\d.,]*) files$/, "$1 file"],
  [/^only the sheet «(.+)»$/, "solo il foglio «$1»"],
  [/^(\d[\d.,]*) rows of (\d[\d.,]*)$/, "$1 righe su $2"],
  [/^(\d[\d.,]*) rows of more than (\d[\d.,]*)$/, "$1 righe su più di $2"],
  [/^larger than (\d+) MB, not uploaded$/, "più grande di $1 MB, non caricato"],
  [/^(\d[\d.,]*) pages of (\d[\d.,]*)$/, "$1 pagine su $2"],
  [/^(\d[\d.,]*) not readable$/, "$1 non leggibili"],
  [/^(\d[\d.,]*) too large$/, "$1 troppo grandi"],
  // projects (#152)
  [/^(\d+) chats$/, "$1 chat"],
  [/^(\d+) projects$/, "$1 progetti"],
  [/^Keep its (\d+) chats$/, "Tieni le sue $1 chat"],
  [/^Also delete its (\d+) chats$/, "Elimina anche le sue $1 chat"],
  // the chat's own model (#149): a fallback to Auto, said in the answer
  [/^The model chosen for this chat \((.+)\) is not available on this node any more: answered with Auto\.$/s, "Il modello scelto per questa chat ($1) non è più disponibile su questo nodo: ha risposto Auto."],
  [/^The model chosen for this chat \((.+)\) is not configured on this node's GPU: answered with Auto\.$/s, "Il modello scelto per questa chat ($1) non è configurato sulla GPU di questo nodo: ha risposto Auto."],
  [/^The model chosen for this chat \((.+?)\) could not be loaded \((.*)\): answered with Auto\.$/s, "Non è stato possibile caricare il modello scelto per questa chat ($1) ($2): ha risposto Auto."],
  [/^The model chosen for this chat \((.+?)\) did not answer this request: it was answered by (.+) \(Auto\)\.$/s, "Il modello scelto per questa chat ($1) non ha risposto a questa richiesta: ha risposto $2 (Auto)."],
  [/^The model chosen for this chat \((.+?)\) did not answer this request: it ran on a mesh peer \((.+)\)\.$/s, "Il modello scelto per questa chat ($1) non ha risposto a questa richiesta: è stata eseguita su un nodo della mesh ($2)."],
  [/^The GPU could not switch models \((.*)\): answered with Auto\.$/s, "La GPU non è riuscita a cambiare modello ($1): ha risposto Auto."],
  [/^(.+) cannot read images: this answer came from the node's default model \(Auto\)\.$/s, "$1 non legge le immagini: ha risposto il modello predefinito del nodo (Auto)."],
  [/^(.+) cannot read images: this step used the node's default model\.$/s, "$1 non legge le immagini: questo passaggio ha usato il modello predefinito del nodo."],
  [/^(.+) cannot make this: nothing will be sent$/s, "$1 non può crearlo: non verrà inviato nulla"],
  [/^(.+) unavailable, made here$/s, "$1 non disponibile, creato qui"],
  [/^(.+) is offline: made on this node instead\.$/s, "$1 non è in linea: creato invece su questo nodo."],
  [/^(.+) (refuses this node's access|runs an incompatible version|is no longer configured|cannot make it now): made on this node instead\.$/s,
    "$1 non è utilizzabile: creato invece su questo nodo."],
  [/^Done on (.+), not copied here: (.+)\. Use Retry copy in Activity\.$/s,
    "Fatto su $1, non copiato qui: $2. Usa Riprova la copia in Attività."],
  // what a job waits for in the GPU queue (#147)
  [/^another program holds the GPU lock \((.+)\)$/s, "un altro programma tiene il blocco della GPU ($1)"],
  [/^the GPU is switching from (.+) to (.+)$/, "la GPU sta passando da $1 a $2"],
  [/^(.+) lets the others take a turn first$/, "$1 lascia prima il turno agli altri"],
  [/^(.+) is working on the GPU$/, "$1 sta lavorando sulla GPU"],
  [/^(.+) has the GPU for its minimum turn$/, "$1 tiene la GPU per il suo turno minimo"],
  [/^the image worker says the GPU is busy \((.+)\)$/s, "il worker delle immagini dice che la GPU è occupata ($1)"],
  [/^another (clip|song|picture) is rendering on the worker$/, (m, w) => `${{ clip: "un altro video", song: "un'altra canzone", picture: "un'altra immagine" }[w]} è in lavorazione sul worker`],
  // Stop: no confirmation in time, a worker that refused or did not answer (#146)
  [/^No confirmation from the worker after (\d+) s: the job is still running\.$/, "Nessuna conferma dal worker dopo $1 s: il lavoro è ancora in corso."],
  [/^The (video|music) worker refused the stop \(HTTP (\d+)\)\.$/, (m, w, c) => `Il worker ${w === "video" ? "video" : "musicale"} ha rifiutato l'arresto (HTTP ${c}).`],
  [/^The (video|music) worker did not answer the stop \((\w+)\)\.$/, (m, w, e) => `Il worker ${w === "video" ? "video" : "musicale"} non ha risposto all'arresto (${e}).`],
  [/^Canvas, (\d+) results$/, "Tela, $1 risultati"],
  [/^(\d+) files$/, "$1 file"],
  [/^(\d+) models ready$/, "$1 modelli pronti"],
  [/^(.+) is offline: nothing will be sent$/s, "$1 non è in linea: non verrà inviato nulla"],
  [/^(.+) refuses this node's access: nothing will be sent$/s, "$1 rifiuta l'accesso di questo nodo: non verrà inviato nulla"],
  [/^(.+) is no longer configured: nothing will be sent$/s, "$1 non è più configurato: non verrà inviato nulla"],
  [/^(.+) runs an incompatible version: nothing will be sent$/s, "$1 ha una versione incompatibile: non verrà inviato nulla"],
  [/^(\S+ [KMGT]?B) of (\S+ [KMGT]?B) · (\d+) items?$/, (m, a, b, n) => `${a.replace(".", ",")} di ${b.replace(".", ",")} · ${n} ${n === "1" ? "elemento" : "elementi"}`],
  [/^(\d+) protected$/, (m, n) => `${n} ${n === "1" ? "protetto" : "protetti"}`],
  [/^Canvas \((\d+)\)$/, "Tela ($1)"],
  [/^Context: (\S+) \/ (\S+) tokens · (\d+)%$/, "Contesto: $1 / $2 token · $3%"],
  [/^Setup All \((\d+)\)$/, "Scarica tutti ($1)"],
  [/^Shared GGUF with (.+)$/s, (m, rest) => `GGUF condiviso con ${rest.replace(" + Vision projector", " + proiettore visivo")}`],
  [/^([\d.]+) GB free disk$/, "$1 GB liberi su disco"],
  [/^(\d+)\/(\d+) online · Target: (.+)$/, (m, a, b, tg) => `${a}/${b} online · Destinazione: ${tg === "auto" ? "automatica" : tg}`],
  [/^(.+) \(This Device\)$/, "$1 (questo dispositivo)"],
  [/^Single-Node \(([\d.]+) GB\) → (.+)$/s, "Nodo singolo ($1 GB) → $2"],
  [/^CPU ([\d.]+)% · ([\d.]+)\/([\d.]+) GB RAM · Loaded: (.+)$/s, "CPU $1% · $2/$3 GB RAM · Caricati: $4"],
  [/^Handoff: (\d+) tok · History: (\d+) chars \((\d+) turns\) · Files: (\d+) chars · Output: (\d+) tok$/,
    "Passaggio: $1 tok · Cronologia: $2 caratteri ($3 turni) · File: $4 caratteri · Risposta: $5 tok"],
  [/^Working\.\.\. (\d+) actions, (\d+) s$/, "Al lavoro... $1 azioni, $2 s"],
  [/^Run (done|failed|cancelled|applied|discarded)(.*)$/s, (m, st, rest) => `Esecuzione ${{done: "finita", failed: "non riuscita", cancelled: "fermata", applied: "applicata", discarded: "scartata"}[st]}${rest}`],
  [/^(\d+) files changed$/, "$1 file modificati"],
  [/^Finished: (.*)$/s, "Finito: $1"],
  [/^Could not create the link: (.+)$/s, "Impossibile creare il link: $1"],
  [/^(.*)asked (.+?) to free the GPU, waiting for the model to restart$/s, "$1chiesto a $2 di liberare la GPU, attendo che il modello riparta"],
  [/^(.*)waiting for the GPU to be free \((.+?) is using it(?:, (\d+) min so far)?\)$/s, (m, pre, who, mins) => `${pre}in attesa che la GPU si liberi (la sta usando ${who}${mins ? `, da ${mins} min` : ""})`],
  [/^(.*)waiting for the GPU to be free(.*)$/s, "$1in attesa che la GPU si liberi$2"],
  [/^In use now: (.+) \(measured on this machine: (\d+)\/(\d+) code tasks, against (\d+)\/(\d+) for (.+)\)$/s, "In uso ora: $1 (misurato su questa macchina: $2/$3 compiti di codice, contro $4/$5 di $6)"],
  [/^In use now: (.+) \(measured on this machine: ([\d.]+) tok\/s, against ([\d.]+) tok\/s for (.+)\)$/s, "In uso ora: $1 (misurato su questa macchina: $2 tok/s, contro $3 tok/s di $4)"],
  [/^Measured here: (\d+)\/(\d+) code tasks · (\d+) tok\/s$/, "Misurato qui: $1/$2 compiti di codice · $3 tok/s"],
  [/^Measuring model (\d+) of (\d+): (.*?): task (\d+)\/(\d+)$/s, "Misuro il modello $1 di $2: $3, compito $4/$5"],
  [/^Measuring model (\d+) of (\d+): (.*?): long read$/s, "Misuro il modello $1 di $2: $3, lettura lunga"],
  [/^Measuring model (\d+) of (\d+): (.*)$/s, "Misuro il modello $1 di $2: $3"],
  [/^Could not read the repository: (.*)$/s, "Impossibile leggere il repository: $1"],
  [/^Could not add the model: (.*)$/s, "Impossibile aggiungere il modello: $1"],
  [/^Measurement failed: (.*)$/s, "Misura non riuscita: $1"],
  [/^Could not start the measurement: (.*)$/s, "Impossibile avviare la misura: $1"],
  [/^GPU in use by (.+) \(ready for chat\)$/, "GPU in uso da $1 (pronta per la chat)"],
  [/^GPU in use by (.+) for (\d+) min: chat waits for it$/, "GPU in uso da $1 da $2 min: la chat aspetta che finisca"],
  [/^GPU in use by (.+): chat waits for it$/, "GPU in uso da $1: la chat aspetta che finisca"],
  [/^(.+): idle$/, "$1: inattivo"],
  [/^(.+): taking the GPU$/, "$1: sta prendendo la GPU"],
  [/^(.+): using the GPU$/, "$1: sta usando la GPU"],
  [/^(.+): giving the GPU back$/, "$1: sta restituendo la GPU"],
  [/^(.+): not reachable$/, "$1: non raggiungibile"],
  [/^(.*)· queued \((\d+) ahead\)(.*)$/s, "$1· in coda ($2 davanti)$3"],
  [/^(.*)· testing the app(.*)$/s, "$1· provo l'app$2"],
  [/^(.*)· fixing the app(.*)$/s, "$1· correggo l'app$2"],
  [/^The app crashed in a test run \((.+)\), so it was fixed automatically\.$/s, "L'app si è bloccata durante una prova ($1): l'ho fatta correggere automaticamente."],
  [/^The app may not work: a test run failed \((.+)\)\. Use Fix it in the canvas or Regenerate\.$/s, "L'app potrebbe non funzionare: una prova è fallita ($1). Usa Correggi nel canvas o Rigenera."],
  [/^The app in the canvas \((.+?)\) crashes with this JavaScript error: "(.*)"(?: at line (\d+))?\. Fix the bug and return the complete corrected file in one ```html block\.$/s, (m, f, e, l) => `L'app nel canvas (${f}) si blocca con questo errore JavaScript: "${e}"${l ? ` alla riga ${l}` : ""}. Correggi il bug e restituisci il file completo corretto in un unico blocco \`\`\`html.`],
  [/^The app stopped with an error: (.+)$/s, "L'app si è bloccata con un errore: $1"],
  [/^The script is incomplete: the answer was cut off before the end \(SyntaxError: (.+)\)\. Press Regenerate\.$/s, "Lo script è incompleto: la risposta si è interrotta prima della fine (SyntaxError: $1). Premi Rigenera."],
  [/^⚠ (.+?) rejected the request \(invalid token\), so this step ran on this device with (.+?)\. Pair this device with (.+?) again \(Mesh, PIN\)\.$/s, "⚠ $1 ha rifiutato la richiesta (token non valido): questo passaggio è stato eseguito su questo dispositivo con $2. Associa di nuovo questo dispositivo a $3 (Mesh, PIN)."],
  [/^⚠ (.+?) did not answer \((.+?)\), so this step ran on this device with (.+?)\.$/s, "⚠ $1 non ha risposto ($2): questo passaggio è stato eseguito su questo dispositivo con $3."],
  [/^Served by the external llama-server at (.+)$/s, "Servito dal llama-server esterno su $1"],
  [/^Other apps were using ([\d.]+) GB of ([\d.]+) GB(.*?) when LocalMesh measured the GPU, so it is using smaller models \(budget ([\d.]+) GB\)\. Free the GPU, then detect it again\.$/s, "Altre app usavano $1 GB su $2 GB$3 quando LocalMesh ha misurato la GPU, quindi usa modelli più piccoli (budget $4 GB). Libera la GPU e poi rilevala di nuovo."],
  [/^GPU free: budget ([\d.]+) GB$/, "GPU libera: budget $1 GB"],
  [/^Could not detect the GPU again: (.*)$/s, "Impossibile rilevare di nuovo la GPU: $1"],
  [/^(\d+)\/(\d+) models ready · ([\d.]+) GB · GPU busy$/, "$1/$2 modelli pronti · $3 GB · GPU occupata"],
  [/^Updated (\w+) -> (\w+)\. Restart LocalMesh and refresh your browser\.$/, "Aggiornato $1 → $2. Riavvia LocalMesh e ricarica la pagina."],
  [/^Updated (\w+) -> (\w+) \(dependencies refreshed\)\. Restart LocalMesh and refresh your browser\.$/, "Aggiornato $1 → $2 (dipendenze aggiornate). Riavvia LocalMesh e ricarica la pagina."],
  [/^Updated (\w+) -> (\w+)\. Dependencies changed: stop LocalMesh, run (.+), then start LocalMesh again\.$/s, "Aggiornato $1 → $2. Sono cambiate le dipendenze: ferma LocalMesh, esegui $3 e poi riavvialo."],
  [/^Already up to date \((\w+)\)\.$/, "Già aggiornato ($1)."],
  [/^LocalMesh is up to date \(([\w.]+)\)\.$/, "LocalMesh è aggiornato ($1)."],
  [/^Update available: (\w+) -> ([\w.]+)( \(offline: last known release\))?$/, (m, a, b, off) => `Aggiornamento disponibile: ${a} → ${b}${off ? " (offline: ultima versione nota)" : ""}`],
  [/^This build \((\w+)\) is newer than the latest release ([\w.]+)\.$/, "Questa versione ($1) è più recente dell'ultima release $2."],
  [/^Release ([\w.]+) is available, but this checkout has local changes on another line: update by hand\.$/, "È disponibile la release $1, ma questa copia ha modifiche locali su un'altra linea: aggiorna a mano."],
  [/^No release published yet\.$/, "Nessuna release pubblicata."],
  [/^That address is this LocalMesh node itself, not another machine\.$/, "Quell'indirizzo è questo stesso nodo LocalMesh, non un'altra macchina."],
  [/^This is not a Blender script \(it never imports bpy\)\. Press Regenerate to get a Blender 3D script\.$/, "Non è uno script Blender (non importa bpy). Premi Rigenera per ottenere uno script 3D per Blender."],
  [/^The script imports (.+), which is not available inside Blender\. Press Regenerate to get a pure Blender \(bpy\) script\.$/, "Lo script importa $1, che non è disponibile in Blender. Premi Rigenera per ottenere uno script Blender (bpy) puro."],
  [/^Download started: (.+)$/, "Download avviato: $1"],
  [/^Model ready: (.+) \((.+) MB\)$/, "Modello pronto: $1 ($2 MB)"],
  [/^Download error: (.+)$/s, "Errore di download: $1"],
  [/^Download paused: (.+) \(click Resume to continue\)$/, "Download in pausa: $1 (tocca Riprendi per continuare)"],
  [/^Connection lost: (.+)\. The download continues on the server\.$/s, "Connessione persa: $1. Il download continua sul server."],
  [/^(\d+) download\(s\) failed or were cancelled — click Retry to resume$/, "$1 download non riusciti o annullati: tocca Riprova per riprendere"],
  [/^Downloading (\d+)\/(\d+)\.\.\.$/, "Download $1/$2..."],
  [/^(.+) left$/, "$1 rimanenti"],
  [/^(\d+)\/(\d+) models ready · (.+) GB$/, "$1/$2 modelli pronti · $3 GB"],
  [/^Completed in (.+)s$/, "Completato in $1 s"],
  [/^Canvas \((\d+)\)$/, "Canvas ($1)"],
  [/^Error: (.+)$/s, "Errore: $1"],
  [/^Connection interrupted: (.+)\. Reopen the chat from History to check if it finished\.$/s, "Connessione interrotta: $1. Riapri la chat dalla cronologia per vedere se è terminata."],
  [/^Delete the chat "(.+)"\? This cannot be undone\.$/s, "Eliminare la chat «$1»? L'operazione non si può annullare."],
  [/^Delete chat: (.+)$/s, "Elimina chat: $1"],
  [/^Delete (.+) from disk to free space\?$/s, "Eliminare $1 dal disco per liberare spazio?"],
  [/^Deleted (.+) \((.+) GB freed\)$/, "Eliminato $1 ($2 GB liberati)"],
  [/^Delete (\d+) unused\/legacy GGUF files \((.+) GB\)\?$/, "Eliminare $1 file GGUF inutilizzati/obsoleti ($2 GB)?"],
  [/^Context window updated: (.+)$/, "Finestra di contesto aggiornata: $1"],
  [/^Context compacted \((\d+) turns summarized\)$/, "Contesto compattato ($1 turni riassunti)"],
  [/^Switched to (.+)$/, "Passato a $1"],
  [/^Execution target saved: (.+)$/, "Destinazione salvata: $1"],
  [/^Connected peer: (.+)$/, "Peer collegato: $1"],
  [/^Removed peer: (.+)$/, "Peer rimosso: $1"],
  [/^Paired with (.+)$/, "Abbinato a $1"],
  [/^Added peer: (.+)$/, "Peer aggiunto: $1"],
  [/^Could not add peer: (.+)$/s, "Impossibile aggiungere il peer: $1"],
  [/^Indexed (\d+) files \((\d+) chunks\)(.*)$/s, "Indicizzati $1 file ($2 blocchi)$3"],
  [/^ — limit reached, pick a smaller folder for the rest$/, " — limite raggiunto, scegli una cartella più piccola per il resto"],
  [/^Indexing failed: (.+)$/s, "Indicizzazione non riuscita: $1"],
  [/^Knowledge Base unavailable: (.+)$/s, "Knowledge Base non disponibile: $1"],
  [/^Could not clear: (.+)$/s, "Impossibile svuotare: $1"],
  [/^(\d+) files · (\d+) searchable chunks(.*)$/, "$1 file · $2 blocchi ricercabili$3"],
  [/^Search by meaning: (\d+) of (\d+) chunks ready\.$/, "Ricerca per significato: pronti $1 blocchi su $2."],
  [/^ \(showing the (\d+) most recent\)$/, " (mostrati i $1 più recenti)"],
  [/^(\d+) chunks$/, "$1 blocchi"],
  [/^Linked (\d+) local model\(s\) \((.+) GB saved, 0 copy!\)$/, "Collegati $1 modelli locali ($2 GB risparmiati, nessuna copia!)"],
  [/^Engine updated \((.+)\)$/, "Motore aggiornato ($1)"],
  [/^Attached locally: (.+)$/, "Allegato in locale: $1"],
  [/^On-Device WebGPU ready: (.+)$/, "WebGPU sul dispositivo pronto: $1"],
  [/^Loaded (.+) in browser WebGPU cache \(works offline\)\.$/, "$1 caricato nella cache WebGPU del browser (funziona offline)."],
  [/^Active profile: (.+)$/, "Profilo attivo: $1"],
  [/^Pairing PIN for (.+)$/, "PIN di abbinamento per $1"],
  [/^(.+) GB used · (\d+) files$/, "$1 GB usati · $2 file"],
  [/^Blender 3D ready (.+)$/, "Blender 3D pronto $1"],
  [/^(Blender error|Blender request error|Viewer error|App update error|Engine update error|Import error|LAN scan error|Pairing error|RPC update error|On-Device load error|Error reading file|Delete error|Could not save target preference): (.*)$/s,
    (m, a, b) => `${IT_ERRORS[a] || a}: ${t(b)}`],
];

const IT_ERRORS = {
  "Blender error": "Errore Blender",
  "Blender request error": "Errore nella richiesta a Blender",
  "Viewer error": "Errore del visualizzatore",
  "App update error": "Errore di aggiornamento app",
  "Engine update error": "Errore di aggiornamento motore",
  "Import error": "Errore di importazione",
  "LAN scan error": "Errore di ricerca LAN",
  "Pairing error": "Errore di abbinamento",
  "RPC update error": "Errore di aggiornamento RPC",
  "On-Device load error": "Errore di caricamento sul dispositivo",
  "Error reading file": "Errore di lettura del file",
  "Delete error": "Errore di eliminazione",
  "Could not save target preference": "Impossibile salvare la destinazione",
};

const DICTS = { it: { exact: IT, patterns: IT_PATTERNS } };

// Never translate model output, user text, code, chat titles or file names.
const SKIP_SELECTOR =
  ".answer, .user-text, pre, code, textarea, .session-title, .canvas-body, .think-body, .timeline, .md-table-wrap, [data-no-i18n], script, style";

function storedLang() {
  try {
    return localStorage.getItem(STORAGE_KEY) || "";
  } catch (_) {
    return "";
  }
}

export function detectLang() {
  const saved = storedLang();
  if (saved && SUPPORTED_LANGS[saved]) return saved;
  const nav = (navigator.languages && navigator.languages[0]) || navigator.language || "en";
  return nav.toLowerCase().startsWith("it") ? "it" : "en";
}

let LANG = detectLang();

export function currentLang() {
  return LANG;
}

/** Translate one string (exact key, then patterns). Unknown strings are returned unchanged. */
export function t(text) {
  const dict = DICTS[LANG];
  if (!dict || text == null) return text;
  const raw = String(text);
  const trimmed = raw.trim();
  if (!trimmed) return raw;
  let out = dict.exact[trimmed];
  if (out === undefined) {
    for (const [re, rep] of dict.patterns) {
      if (re.test(trimmed)) {
        out = trimmed.replace(re, rep);
        break;
      }
    }
  }
  if (out === undefined) return raw;
  // keep surrounding whitespace (icons + labels rely on it)
  const lead = raw.match(/^\s*/)[0];
  const trail = raw.match(/\s*$/)[0];
  return lead + out + trail;
}

/** True when the Italian dictionary knows the string (also when Italian keeps the same text). Used by the CI check. */
export function hasTranslation(text, lang = "it") {
  const dict = DICTS[lang];
  const s = String(text ?? "").trim();
  return !!dict && (Object.prototype.hasOwnProperty.call(dict.exact, s) || dict.patterns.some(([re]) => re.test(s)));
}

const ATTRS = ["placeholder", "title", "aria-label"];
const ORIGINAL = new WeakMap(); // node -> original English text (to switch language back at runtime)

function skip(el) {
  return !el || (el.closest && el.closest(SKIP_SELECTOR));
}

// Attributes (placeholder/title/aria-label) are UI, even on a textarea or a code block's button.
const SKIP_ATTR_SELECTOR = ".answer, .user-text, .canvas-body, .think-body, [data-no-i18n]";
function skipAttrs(el) {
  return !el || (el.closest && el.closest(SKIP_ATTR_SELECTOR));
}

function translateTextNode(node) {
  const parent = node.parentElement;
  if (skip(parent)) return;
  const original = ORIGINAL.has(node) ? ORIGINAL.get(node) : node.nodeValue;
  const next = LANG === "en" ? original : t(original);
  if (next !== node.nodeValue) {
    ORIGINAL.set(node, original);
    node.nodeValue = next;
  }
}

function translateAttrs(el) {
  if (skipAttrs(el)) return;
  for (const name of ATTRS) {
    if (!el.hasAttribute(name)) continue;
    const key = `data-i18n-orig-${name}`;
    const original = el.getAttribute(key) ?? el.getAttribute(name);
    const next = LANG === "en" ? original : t(original);
    if (next !== el.getAttribute(name)) {
      if (!el.hasAttribute(key)) el.setAttribute(key, original);
      el.setAttribute(name, next);
    }
  }
}

export function translateTree(root) {
  if (!root) return;
  if (root.nodeType === Node.TEXT_NODE) {
    translateTextNode(root);
    return;
  }
  if (root.nodeType !== Node.ELEMENT_NODE && root.nodeType !== Node.DOCUMENT_NODE) return;
  if (root.nodeType === Node.ELEMENT_NODE) {
    translateAttrs(root);
    if (skip(root)) return;
  }
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
    acceptNode(n) {
      if (n.nodeType === Node.ELEMENT_NODE) {
        return n.matches(SKIP_SELECTOR) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT;
      }
      return NodeFilter.FILTER_ACCEPT;
    },
  });
  let n = walker.nextNode();
  while (n) {
    if (n.nodeType === Node.TEXT_NODE) translateTextNode(n);
    else translateAttrs(n);
    n = walker.nextNode();
  }
  // Elements whose text is skipped (textarea, code buttons) still get their attributes translated
  if (root.querySelectorAll) {
    root.querySelectorAll("textarea, [placeholder], [aria-label], [title]").forEach((el) => {
      if (el.closest(SKIP_SELECTOR)) translateAttrs(el);
    });
  }
}

let observer = null;

export function startI18n() {
  document.documentElement.lang = LANG;
  if (document.title) document.title = LANG === "en" ? "LocalMesh — Local AI Workspace" : t("LocalMesh — Local AI Workspace");
  translateTree(document.body);
  if (observer) return;
  observer = new MutationObserver((records) => {
    if (LANG === "en") return;
    for (const r of records) {
      if (r.type === "childList") {
        r.addedNodes.forEach((n) => translateTree(n));
      } else if (r.type === "characterData") {
        const node = r.target;
        // Ignore the mutation caused by our own translation; otherwise the app rewrote the text.
        if (ORIGINAL.has(node) && t(ORIGINAL.get(node)) === node.nodeValue) continue;
        ORIGINAL.delete(node);
        translateTextNode(node);
      } else if (r.type === "attributes" && ATTRS.includes(r.attributeName)) {
        const el = r.target;
        const key = `data-i18n-orig-${r.attributeName}`;
        const orig = el.getAttribute(key);
        if (orig !== null && t(orig) === el.getAttribute(r.attributeName)) continue;
        el.removeAttribute(key);
        translateAttrs(el);
      }
    }
  });
  observer.observe(document.body, {
    subtree: true,
    childList: true,
    characterData: true,
    attributes: true,
    attributeFilter: ATTRS,
  });
}

/** Switch language at runtime (persisted). */
export function setLang(lang) {
  try {
    if (lang === "auto") localStorage.removeItem(STORAGE_KEY);
    else if (SUPPORTED_LANGS[lang]) localStorage.setItem(STORAGE_KEY, lang);
    else return;
  } catch (_) {}
  LANG = detectLang();
  startI18n();
}
