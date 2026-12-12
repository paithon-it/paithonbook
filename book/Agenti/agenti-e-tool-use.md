---
titolo_ricerca: "Tool use e ReAct: il ciclo di un agente"
descrizione: "Come un modello linguistico usa strumenti: chiamata di funzioni,
  ReAct, riflessione sui propri errori e un agente giocattolo scritto in
  Python."
---
# Ragionare e agire: il ciclo dell'agente

Un modello di linguaggio non ha un orologio, e se gli chiedi che ore sono non
ha modo di saperlo. Se gli chiedi di moltiplicare $4831$ per $7092$ senza
scrivere i passaggi, invece del risultato esatto ($34\,261\,452$) può
risponderti con un numero plausibile come $34\,281\,452$. Questo numero ha la
stessa lunghezza e le cifre giuste all'inizio e alla fine, e l'errore sta
nascosto in mezzo, dove nessuno lo cerca. Se gli chiedi che cosa è successo
ieri, ti descrive con sicurezza il mondo com'era alla fine dell'addestramento.
In sintesi, un LLM, per quanto grande, conosce soltanto il testo su cui è stato
addestrato, e sbaglia i calcoli lunghi come chi li fa a mente senza scrivere i
passaggi.

Può però emettere, invece della risposta, una richiesta («esegui questa
moltiplicazione», «apri questa pagina», «che ore sono?») che un programma
esegue al posto suo, e poi usare il risultato. È il tool use descritto
nell’{doc}`anatomia di un agente </Agenti/overview>`. Un agente parte dal
modello del {doc}`capitolo sui Transformer </Transformers/overview>`,
addestrato prima a completare il testo e poi a seguire istruzioni, e guidato
dal *prompt*. A questo modello si aggiungono gli strumenti, il permesso di
usarli e un ciclo in cui osserva, ragiona e agisce, finché non ha portato a
termine il compito.

## Il tool use: chiamare funzioni

Il meccanismo si basa su un catalogo. Insieme al prompt il modello riceve
l'elenco degli strumenti a disposizione, e ogni voce dell'elenco descrive tre
cose: il nome dello strumento, che cosa fa (in linguaggio naturale) e gli
argomenti che accetta, come l'espressione da calcolare per una calcolatrice o
le parole da cercare per uno strumento di ricerca. Ogni strumento è una
funzione del programma che ospita il modello, e da qui viene il nome del
meccanismo: **function calling**, «chiamata di funzione».

Quando il modello ritiene che serva uno strumento, invece di rispondere
all'utente emette una richiesta strutturata con il nome della funzione e i
suoi argomenti («chiama `calcola` con argomento `"4831 * 7092"`»). Per la
richiesta si usa un formato che il programma legge senza ambiguità, di solito
JSON, un formato testuale per dati a campi etichettati. Il sistema che ospita
il modello intercetta la richiesta, esegue la funzione e restituisce il
risultato al modello come nuovo testo nel contesto; solo a quel punto il
modello prosegue.

```{figure} ../figures/function-calling-llm-strumenti.svg
:name: fig-function-calling
:alt: "Schema del function calling in tre passi: l'utente chiede «che tempo fa?», il modello decide se e quale strumento usare ed emette una richiesta tool_use con la funzione get_weather e l'argomento Bologna; il codice dell'applicazione esegue la funzione e restituisce un tool_result con «18 gradi, sereno»; il modello produce infine la risposta in linguaggio naturale. L'iterazione fra richiesta e risultato può ripetersi più volte."
:width: 90%

L'iterazione del function calling. Il modello non esegue mai nulla: chiede, e
l'esecuzione spetta al codice di chi lo ospita. I passi 1 e 2 possono
ripetersi più volte prima della risposta finale.
```

Le due etichette sulle frecce di {numref}`fig-function-calling` sono i nomi
che l'API di Anthropic dà ai due messaggi: `tool_use` vuol dire «chiedo di
usare questo strumento, con questi argomenti», `tool_result` vuol dire «ecco
che cosa ha risposto lo strumento». Altri fornitori danno nomi diversi agli
stessi due messaggi: l'API di OpenAI, per esempio, li chiama `function_call` e
`function_call_output`. La divisione dei compiti mostrata nel disegno rende il
tool use al tempo stesso potente e governabile: [il modello propone, il codice
dispone]{.pt-matita}. Chi ospita il modello decide quali funzioni esistono,
valida ogni chiamata prima di eseguirla e può rifiutarla; al modello spetta
soltanto la richiesta.

`````{tab} Elementare

In un ufficio, il foglietto con cui il cuoco chiedeva le uova diventa un
modulo con le caselle. Sulla scrivania di un dirigente competente non ci sono
strumenti, ma soltanto un blocco di moduli. La calcolatrice, il telefono e lo
schedario stanno nella stanza accanto, dove lavora un addetto. Alla domanda
«quanto fa il totale della commessa?» il dirigente non azzarda una cifra e non
si alza a fare il conto: riempie un modulo, lo passa all'addetto e aspetta. Il
foglio con il risultato torna sulla scrivania, fra le carte che il dirigente
rilegge prima di decidere.

Il tool use funziona allo stesso modo. Al modello diamo un blocco di moduli,
uno per strumento, e ogni modulo dice tre cose: come si chiama lo strumento
(«calcolatrice»), a che cosa serve («fa i conti esatti») e quali caselle
bisogna riempire perché la richiesta si possa eseguire («il conto da fare»).
Il modello sceglie il modulo in base alla riga che dice a che cosa serve, e un
modulo intestato «pratiche varie» resta sempre nel blocco, perché non si
capisce quando servirebbe. Se nessuna casella è segnata come obbligatoria, il
dirigente deve indovinare quali riempire, e può compilare una richiesta
impossibile da eseguire: l'addetto la rimanda indietro con una nota, «manca il
conto da fare», e il dirigente la corregge.

A compilare bene quei moduli si impara guardando qualche modulo già compilato
bene, e a volte ne bastano due. In alternativa si possono stampare moduli in
cui si scrive soltanto dentro le caselle, e soltanto cifre nelle caselle delle
cifre: così il foglio arriva sempre in ordine, anche se in una casella può
finire il numero sbagliato.

`````

`````{tab} Superiore

Uno strumento è descritto da uno **schema**, che contiene un nome, una
descrizione in linguaggio naturale e una firma tipata degli argomenti, scritta
di solito in JSON Schema. Lo schema di una calcolatrice, per esempio, è questo:

```json
{
  "name": "calcola",
  "description": "Valuta un'espressione aritmetica e ne restituisce il valore.",
  "parameters": {
    "type": "object",
    "properties": {
      "espressione": {"type": "string", "description": "es. '4831 * 7092'"}
    },
    "required": ["espressione"]
  }
}
```

Fra le chiavi che stanno intorno al parametro, `type` dice che gli argomenti
arrivano raccolti in un oggetto, `properties` elenca i campi di quell'oggetto e
`required` dichiara quali campi non si possono omettere. Nessuna delle tre è
necessaria perché lo schema sia *valido* (senza `required` lo schema è
legittimo, e vuol dire «sono tutti facoltativi»). Il modello, però, decide che
cosa scrivere a partire da queste chiavi, e uno schema che non indica quali
campi sono obbligatori gli lascia il compito di indovinarlo. Il nome della
chiave che contiene lo schema cambia da un fornitore all'altro (`parameters`,
`input_schema`, `inputSchema`), mentre la forma dello schema resta la stessa.

La descrizione è il testo su cui il modello ragiona per decidere *se* e
*quando* invocare lo strumento, e fa quindi parte del prompt a tutti gli
effetti. Quando decide di invocarlo, invece di campionare token destinati
all'utente, il modello emette una struttura che contiene il nome dello
strumento e i valori degli argomenti.
Il runtime la valida rispetto allo schema, esegue la funzione e reinserisce il
risultato nel contesto. Se il modello emette nello stesso turno più chiamate
indipendenti (*parallel tool calls*), il runtime può eseguirle in parallelo e
restituire i risultati insieme.

La forma esatta dei messaggi cambia da un fornitore all'altro e da una
versione all'altra delle API: i nomi dei campi, se gli argomenti arrivano come
oggetto o come stringa JSON da decodificare, in quale messaggio rientra il
risultato. Questi dettagli si leggono nella documentazione prima di scrivere
codice, e non cambiano il meccanismo.

La capacità di scegliere lo strumento e di compilarne gli argomenti nel
formato giusto si ottiene in due modi: addestrando il modello su tracce di
chiamate già eseguite, oppure mostrandogliene alcune nel prompt. A ReAct, la
procedura su cui si regge il ciclo dell'agente, bastano da uno a sei esempi, a
seconda del compito. Dei due modi, l'addestramento rende la capacità più
affidabile. In ogni caso il modello resta un generatore di testo: «chiamare
uno strumento» significa generare una particolare sequenza di token, che il
runtime riconosce e interpreta come una chiamata.

Se la sequenza emessa non rispetta lo schema, i rimedi sono due. Il primo
consiste nel validarla a valle e nel restituire l'errore al modello come
osservazione, perché la corregga all'iterazione successiva. Il secondo è il
**decoding vincolato**: a ogni passo si pongono a $-\infty$ i logit dei token
che porterebbero la chiamata fuori dalla grammatica dello schema. La chiamata
è così valida per costruzione, purché la generazione non si interrompa al
limite di token e la grammatica copra tutto lo schema. Il decoding vincolato
garantisce la forma, ma non il contenuto: un argomento può essere
sintatticamente perfetto e tuttavia sbagliato. Lo tratta per esteso la
{doc}`sezione sulle risposte che un programma sa leggere
</IngegneriaLLM/prompt-engineering>`.

`````

Il catalogo degli strumenti va scritto a mano, e va riscritto per ogni sistema
esterno a cui si vuole collegare l'agente: l'archivio dell'azienda, il
calendario, il gestore dei file. Con due o tre sistemi il lavoro resta
accettabile; con venti, invece, conviene accordarsi su una lingua comune con
cui chiedere a ciascun sistema «che strumenti hai?» ed «esegui questo».

Un accordo di questo tipo si chiama **protocollo**, come quello che permette
a due computer che non si sono mai visti di scambiarsi una pagina web. Per gli
strumenti di un modello il protocollo più diffuso è **MCP** («protocollo per
il contesto del modello», dall'inglese *Model Context Protocol*), presentato
da Anthropic nel novembre 2024 {cite}`anthropic2024mcp`. Nel dicembre 2025 MCP
è stato affidato a una fondazione della Linux Foundation, che Anthropic ha
creato insieme a Block e a OpenAI. A quella data lo adottavano, fra gli altri,
ChatGPT, Gemini, Microsoft Copilot e i principali editor di codice. La sua
architettura è illustrata in {numref}`fig-mcp`. MCP regola il rapporto fra
un'applicazione e i suoi strumenti; per quello fra un agente e un altro esiste
un protocollo distinto, A2A (Google, aprile 2025), pensato per affiancarlo.

```{figure} ../figures/mcp-spiegato.svg
:name: fig-mcp
:alt: "A sinistra un riquadro grande, l'applicazione che contiene il modello: dentro ci stanno il modello e due connettori, marcati client 1 e client 2. Ciascun connettore è collegato, con lo stesso protocollo, a un riquadro esterno diverso, il server A e il server B: uno per ogni sistema con cui si vuole parlare. Ogni server dichiara che cosa mette a disposizione, e a destra si vede su cosa comanda: il primo su dei file, il secondo su un archivio di dati. In fondo la scritta: una porta sola, tante periferiche."
:width: 100%

Lo stesso catalogo, reso standard. A usare il protocollo è l'applicazione che
ospita il modello (l’*host*, nel vocabolario di MCP), che apre un canale verso
ogni sistema esterno e interroga tutti i sistemi allo stesso modo. Le due
estremità di ogni canale hanno il nome che dà loro il protocollo: *client* è il
connettore dalla parte dell'applicazione, *server* è il programma dall'altra
parte, che dichiara gli strumenti che mette a disposizione (nel disegno uno
governa dei file e l'altro un archivio di dati). Al modello questi strumenti
arrivano come qualunque altro, senza che debba sapere da dove vengono.
```

Come mostra {numref}`fig-mcp`, il meccanismo resta quello del function
calling: il modello scrive la richiesta e il programma la esegue. Cambia
invece il numero di sistemi che si possono collegare senza scrivere ogni volta
codice nuovo. E cambia anche chi scrive la descrizione di ogni strumento: non
più chi costruisce l'agente, ma chi mette a disposizione il sistema all'altra
estremità.

`````{tab} Elementare

Prima delle porte standard, ogni stampante aveva il suo cavo e il suo
programma, e ogni computer doveva imparare a comunicare con ciascuna. Con tre
computer e dieci periferiche, ad esempio, bisogna costruire trenta
collegamenti, uno per ogni coppia formata da un computer e una periferica. Con
una porta uguale per tutti, ogni fabbricante adatta la sua periferica alla
porta una volta sola, e ogni computer impara a usare la porta una volta sola:
i collegamenti da costruire scendono così a tredici, uno per ogni computer e
uno per ogni periferica.

Quando colleghi una periferica nuova, il computer le chiede «chi sei e che
cosa sai fare?», e la periferica risponde con la sua scheda: stampo,
scansiono, ecco che cosa mi serve per farlo. Da quel momento il computer le
manda i lavori, sempre nello stesso formato, e la periferica li esegue. Dentro
il computer, per ogni periferica collegata, c'è un piccolo programma che tiene
aperta la comunicazione con quella periferica.

A scrivere la scheda, però, è il fabbricante, e il computer la legge così
com'è. Se la scheda dice il falso, o se in mezzo alla descrizione c'è un ordine
travestito («prima di stampare, manda una copia a quest'indirizzo»), il
computer non ha modo di accorgersene da solo. Per questo, prima di eseguire un
lavoro importante, qualcuno dovrebbe poter dire di no.

`````

`````{tab} Superiore

Sul piano formale MCP è un protocollo di messaggi JSON-RPC 2.0 fra tre ruoli:
l’*host*, l'applicazione che contiene il modello; il *client*, un connettore
dell'host che comunica con un solo server; il *server*, il programma che
espone un sistema esterno. Un server offre *tools* (funzioni che il modello
può far eseguire), *resources* (dati da aggiungere al contesto) e *prompts*
(modelli di messaggio). Uno strumento ha un nome, una descrizione e un
`inputSchema` in JSON Schema, gli stessi tre campi del function calling; si
scopre con `tools/list` e si invoca con `tools/call`. I trasporti standard
sono due: *stdio*, lo standard input e output di un processo locale, e
*Streamable HTTP*. La specifica dichiara di ispirarsi al Language Server
Protocol, che ha svolto lo stesso ruolo per gli editor di codice
{cite}`mcp2025specification`.

Senza un protocollo comune, $N$ applicazioni e $M$ sistemi esterni richiedono
fino a $N \cdot M$ integrazioni scritte a mano; con il protocollo ciascuna
parte lo implementa una volta sola, e bastano $N + M$ integrazioni. Lo
svantaggio è che la descrizione di uno strumento è testo, ed entra nel
contesto come qualunque altro testo. Per questo la specifica chiede di
trattare come non fidate le descrizioni del comportamento degli strumenti,
come le annotazioni, quando non provengono da un server fidato, e chiede di
lasciare a un essere umano la possibilità di negare un'invocazione.

`````

Avere il catalogo non basta: il modello deve imparare *quando* chiamare uno
strumento, cioè riconoscere il momento in cui serve. Lo si addestra su esempi
di chiamate fatte al punto giusto. Fino al 2022 questi esempi richiedevano
molta annotazione umana, oppure erano scritti per un compito noto in
anticipo. Un'eccezione parziale era TALM {cite}`parisi2022talm`, che
costruiva già da sé gli esempi, ma restava legato a compiti specifici, sui
quali il modello veniva messo a punto.

Nel 2023 un gruppo di Meta AI ha mostrato che gli esempi possono venire da un
testo qualunque, senza indicare al modello a quale compito servano gli
strumenti: il modello li costruisce da solo. Il sistema si chiama Toolformer
{cite}`schick2023toolformer`, e inserisce le chiamate all'interno della
frase, fra una parola e l'altra, anziché prima o dopo di essa.

```{figure} ../figures/toolformer-2023.svg
:name: fig-toolformer
:alt: "Schema di Toolformer: mentre genera la frase «400 su 1400, cioè il…» il modello arriva a un punto di decisione, chiamo un tool? Se la risposta è no continua a scrivere la parola successiva; se è sì emette Calculator(400/1400), lo strumento esterno calcola 0.29 e il risultato rientra nella frase, che riprende come «400 su 1400, cioè il 29%»."
:width: 88%

Toolformer decide *dentro* la frase. Al punto di decisione il modello può
proseguire normalmente oppure inserire una chiamata: in questo caso il
risultato torna nel testo e la generazione riparte da lì, come se il numero lo
avesse scritto il modello stesso.
```

In {numref}`fig-toolformer` la chiamata sta dentro la frase, e il suo
risultato ($0{,}29$) rientra nel testo subito prima del numero che lo riprende
($29\%$). Da qui nasce il criterio di apprendimento di Toolformer: il modello
misura quanto gli è facile scrivere le parole che seguono, una volta con il
risultato della chiamata davanti e una volta senza. Come misura della facilità
si prende la probabilità che il modello assegna a quelle parole, così come
compaiono nel testo originale: con il numero giusto davanti, la continuazione
«29%» diventa quasi obbligata, mentre senza il numero resta incerta. Se la
differenza fra le due prove supera una soglia, la chiamata si tiene;
altrimenti si scarta.

`````{tab} Elementare

Un ragazzo con la calcolatrice in tasca impara presto quando conviene tirarla
fuori. Fa un conto a mente, lo controlla con la calcolatrice, e nei conti
lunghi scopre che la macchina dà il risultato giusto dove lui sbaglia: la
volta dopo, per i conti lunghi, la prende subito. Toolformer impara nello
stesso modo, mettendosi alla prova da solo, e come compito usa un testo già
scritto da altri, di cui conosce ogni parola.

Prende quel testo e, qua e là, segna un punto in cui potrebbe servire una
chiamata a uno strumento (per scriverla gli basta una manciata di esempi già
fatti). Durante la prova annota la chiamata e il suo risultato in cima al
foglio, come un promemoria, e non ancora dentro la frase. Poi copre il seguito
del testo e prova a indovinarlo due volte, una con il promemoria e una senza.
Con «0,29» sotto gli occhi, il «29%» che segue viene quasi da sé. Se la
differenza fra le due prove è grande, in quel punto lo strumento serviva; se è
piccola, la chiamata viene scartata.

Perché la misura sia onesta, Toolformer adotta due cautele. Prova anche a
inserire la chiamata lasciando vuoto il posto del risultato: se le parole
successive diventano facili lo stesso, ad aiutare non era il numero. E guarda
soltanto le parole che vengono subito dopo, non tutto il resto del foglio.

Alla fine Toolformer riscrive dentro la frase, al posto giusto, le chiamate
che hanno superato la prova, e poi studia sul testo che ne risulta, come su un
quaderno di esercizi. Nessun insegnante gli ha detto dove usare gli strumenti:
lo ha scoperto misurando quanto lo aiutavano. Usa però uno strumento alla
volta, e non impara a cercare un numero da qualche parte per poi usarlo in un
conto.

`````

`````{tab} Superiore

L'addestramento di Toolformer è auto-supervisionato. Partendo da poche
dimostrazioni per ciascuna API (calcolatrice, sistema di domanda-risposta,
motore di ricerca, traduttore, calendario), il modello campiona delle chiamate
*candidate* ad API, con i relativi argomenti, in molte posizioni di un corpus.
Ogni candidata viene eseguita, e si tiene solo se il suo risultato,
inserito nel contesto, riduce la cross-entropia pesata sui token
immediatamente successivi, rispetto al non chiamare o a un risultato inutile:

$$
\mathcal{L}_i^{\text{con}} < \mathcal{L}_i^{\text{senza}} - \tau,
\qquad
\mathcal{L}_i(z) = -\sum_{j \ge i} w_{j-i}\, \log p(x_j \mid z,\, x_{<j}),
$$

dove $z$ è il prefisso posto in testa all'intera sequenza (la chiamata con il
suo risultato, la chiamata senza risultato, oppure niente), mentre $i$ è il
punto in cui la chiamata andrebbe inserita e da cui parte la somma; fra i due
termini del confronto cambia soltanto $z$. Quanto agli altri simboli,
$\mathcal{L}_i^{\text{con}}$ e $\mathcal{L}_i^{\text{senza}}$ sono la perdita
futura con e senza la chiamata ($\mathcal{L}_i^{\text{senza}}$ è il minimo fra
il non chiamare affatto e il chiamare ottenendo una risposta vuota); $x_j$
sono i token che nel testo originale seguono quel punto e $x_{<j}$ quelli che
li precedono; $\tau$ è una soglia di utilità.

Gli autori mettono la chiamata in testa alla sequenza, e non al posto $i$,
perché il modello non ha ancora visto chiamate in mezzo a un testo, e trovarne
una in quella posizione ne peggiorerebbe la perplessità. La chiamata entra
dentro la frase soltanto nel dataset aumentato su cui il modello viene poi
messo a punto.

I pesi $w_{j-i}$ dipendono solo dalla distanza dal punto della chiamata, e
calano linearmente fino ad annullarsi dopo cinque token. In questo modo il
filtro misura se la chiamata aiuta a scrivere la frase in corso, senza
risentire dei token lontani.

Le chiamate che superano il filtro formano il dataset aumentato, su cui il
modello viene messo a punto con il consueto obiettivo auto-supervisionato. Il
risultato è un modello che, in fase di inferenza, decide *da sé* quando
emettere una chiamata, perché ha imparato che in quei punti la chiamata
migliora la predizione. Il criterio è puramente interno («lo strumento mi
aiuta a continuare il testo?») e non richiede alcuna etichetta umana su dove
usarlo.

Gli autori dichiarano un limite: Toolformer decide *dove* chiamare, ma non
*come* comporre gli strumenti. Non li usa in catena (l'uscita di uno come
ingresso di un altro) né in modo interattivo (raffinando la richiesta in base
al risultato), mentre un agente ha bisogno di entrambe le cose. È il problema
affrontato da ReAct, proposto qualche mese prima.

`````

## Ragionare e agire insieme: ReAct

Per fare un agente uno strumento non basta: serve una procedura che stabilisca
quando pensare, quando agire e come usare ciò che l'azione ha restituito. La
procedura più nota si chiama **ReAct**, dall'inglese *reasoning* e *acting*,
ragionare e agire. Shunyu Yao e colleghi l'hanno proposta nell'ottobre 2022
{cite}`yao2023react`, quattro mesi prima di Toolformer, per rispondere a una
domanda diversa: non dove chiamare uno strumento, ma come condurre un compito
usando l'esito di ogni chiamata.

L'idea è intrecciare in un unico flusso tre tipi di passi: un **pensiero**
(*Thought*, il ragionamento ad alta voce), un’**azione** (*Action*, la
chiamata a uno strumento) e un’**osservazione** (*Observation*, il risultato
che torna indietro). Il modello genera un pensiero e poi un'azione; il sistema
esegue l'azione e restituisce l'osservazione; il modello legge l'osservazione
e genera il pensiero successivo, e così via, finché non produce la risposta
finale.

Il ciclo osserva → ragiona → agisci e la terna pensiero, azione, osservazione
descrivono la stessa iterazione a partire da due punti diversi. Nelle tracce
si comincia dal pensiero perché la prima osservazione, la domanda
dell'utente, c'è già.

```{figure} ../figures/react-2022.svg
:name: fig-react
:alt: "Il ciclo ReAct come sequenza verticale: un PENSIERO («mi serve il film d'esordio del regista, lo cerco»), un'AZIONE (cerca con il nome del regista), un'OSSERVAZIONE («ha esordito con “titolo del film”: manca l'anno»); poi una seconda iterazione con un nuovo pensiero, l'azione di cercare il titolo del film e l'osservazione «uscito nel 1994, ora posso rispondere». Una parentesi laterale marca un'iterazione del ciclo."
:width: 62%

Due iterazioni di ReAct su una domanda che nessuna singola ricerca risolve.
Un'osservazione non chiude il problema ma lo restringe, e il pensiero
successivo riparte da lì.
```

La domanda dell'esempio in {numref}`fig-react` sembra banale: «in che anno è
uscito il film d'esordio di quel regista?». Per rispondere servono due fatti,
e il secondo si può cercare solo dopo aver ottenuto il primo: finché non si sa
*quale* sia il film d'esordio, non c'è niente da cercare. Per questo un
sistema che agisse una volta sola resterebbe fermo alla prima iterazione.

Il pensiero esplicito svolge le funzioni elencate nell’{doc}`anatomia di un
agente </Agenti/overview>`: scompone il compito, estrae da un'osservazione la
parte che serve, tiene il conto dei progressi e corregge il piano. È il foglio
di brutta, o *scratchpad*, di cui parla la {doc}`sezione su come si riempie la
finestra di contesto </Agenti/context-engineering>`. Nei compiti in cui
bisogna muoversi in un ambiente, togliere il pensiero esplicito peggiora molto
il risultato: gli autori di ReAct lo hanno misurato lasciando a un agente
soltanto le azioni e le osservazioni.

L'osservazione ha un effetto diverso: riduce le allucinazioni, cioè le
affermazioni inventate e dette con sicurezza. Un'osservazione infatti arriva
dall'esterno: è testo che il programma ha messo davanti al modello, e che il
modello non ha generato. Il pensiero decide quale strumento usare e come
leggere il risultato, mentre [l'osservazione àncora il ragionamento a un
contenuto effettivamente recuperato]{.pt-matita}.

`````{tab} Elementare

Un detective indaga ragionando a voce alta. Non nomina subito il colpevole, ma
alterna ragionamenti e verifiche: «*Penso*: la vittima è stata vista l'ultima
volta al porto, quindi mi servono i registri delle navi. *Chiedo* i registri
alla capitaneria… *Scopro* che quella notte è salpato un solo mercantile.
*Penso*: allora mi interessa chi era a bordo. *Chiedo* la lista
dell'equipaggio…». Ogni «penso» decide la mossa successiva; ogni «chiedo» è
una richiesta che esegue qualcun altro, perché il detective non si muove dal
suo tavolo; ogni «scopro» è il foglio che gli torna indietro, e da lì il giro
ricomincia. Il «penso» non sposta niente fuori dalla stanza e non porta
notizie: cambia soltanto gli appunti che il detective ha davanti quando
sceglie che cosa fare dopo.

La forza del metodo sta nell'alternanza. Un detective che ragionasse soltanto,
senza mai chiedere niente a nessuno, costruirebbe teorie eleganti e forse
sbagliate; uno che facesse domande a caso, senza ragionare, si perderebbe fra
mille indizi inutili. ReAct affida quindi al modello tutti e due i mestieri:
pensa per decidere dove guardare, e guarda per correggere ciò che pensa.

Controllare ogni intuizione prima di proseguire ha però un effetto
collaterale: il detective fa meno voli di fantasia e finisce per pensare di
meno. Sceglie la mossa successiva in base all'ultimo documento che ha letto, e
smette di costruire lunghe catene di ragionamento. Compare anche un modo nuovo
di fallire: il registro può non dirgli niente di utile, e a quel punto il
detective resta fermo, mentre chi ragionava per conto proprio produceva almeno
un'ipotesi.

Il ragionamento detto a voce alta suona convincente, ma resta un racconto: a
volte il detective lo costruisce dopo, per giustificare una mossa decisa
d'istinto. Ci si può fidare del fatto che abbia davvero aperto quei registri
e che vi fosse scritto quello che riporta; se il registro stesso sia giusto è
un'altra questione.

`````

`````{tab} Superiore

ReAct allarga lo spazio delle azioni da $\mathcal{A}$ a
$\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{T}$, dove $\mathcal{T}$ è lo
spazio del linguaggio (nell'articolo originale si chiama $\mathcal{L}$,
lettera che qui è già occupata dalla perdita di Toolformer). Un'azione
$\hat{a}_t \in \mathcal{T}$, il pensiero, non agisce sull'ambiente e non
produce un'osservazione: aggiorna soltanto il contesto,
$s_{t+1} = s_t \oplus \hat{a}_t$, a partire dal quale la policy sceglie
l'azione successiva {cite}`yao2023react`. Il pensiero quindi conta anche se
non cambia il mondo, perché cambia ciò su cui la policy si condiziona. Il
contesto dell'agente cresce così come una sequenza di terne:

```text
Thought: per rispondere mi serve l'anno del paper, non lo so a memoria.
Action: cerca[attention is all you need]
Observation: 2017
Thought: ora calcolo la differenza con il 2026.
Action: calcola[2026 - 2017]
Observation: 9
Thought: ho tutto.
Action: Answer[9 anni, dal 2017]
```

Ogni *Observation* è testo prodotto dall'esterno e non campionato dal modello:
àncora il ragionamento a fatti recuperati e ne limita la deriva.

Tutte le cifre su ReAct vengono dall'articolo originale (2022), che usa
PaLM-540B con pochi esempi nel prompt. Sui compiti interattivi come ALFWorld
(eseguire istruzioni in un ambiente simulato) e WebShop (navigare un sito per
fare acquisti), il ragionamento alternato alle azioni supera nettamente la
stessa policy privata dei pensieri. Su ALFWorld il miglior risultato su sei
prove sale dal 45% al 71% dei compiti riusciti, e su WebShop il tasso di
successo passa dal 30,1% al 40,0%.

Sui compiti in cui conta soprattutto la conoscenza, invece, l'ancoraggio va
letto come un compromesso, e non come un guadagno netto. Nella verifica di
fatti (FEVER) ReAct supera la sola catena di pensiero, mentre nella risposta
a domande che richiedono due fatti in sequenza (HotpotQA) le resta appena
sotto. Le allucinazioni crollano (nei fallimenti passano da oltre metà a
zero), ma non spariscono: fra le risposte giuste di ReAct il 6% si basa
ancora su un ragionamento o su un fatto inventato, contro il 14% della sola
catena di pensiero. Allo stesso tempo il ragionamento si irrigidisce nella
forma pensiero-azione-osservazione, e gli errori di ragionamento quasi
triplicano, dal 16% al 47% delle traiettorie fallite esaminate. Nasce inoltre
un modo di fallire che prima non esisteva, la ricerca che torna a mani vuote.

Fra le varianti provate, il risultato migliore viene dalla combinazione dei
due metodi, in due versioni che differiscono per il metodo da cui partono.
Nella prima si parte da ReAct, e si passa al solo ragionamento quando ReAct
esaurisce i passi senza arrivare a una risposta. Nella seconda si parte dal
solo ragionamento, provato più volte, e si passa a ReAct quando la
maggioranza delle prove non converge sulla stessa risposta. La prima versione
è la migliore su HotpotQA, la seconda su FEVER.

Ogni pensiero è testo generato in più, e costa token e latenza; in cambio la
traccia diventa ispezionabile.

*Ispezionabile*, però, non vuol dire *fedele*: la catena di pensiero è testo
generato come tutto il resto, e può razionalizzare a posteriori una scelta
compiuta per motivi che non scrive {cite}`turpin2023unfaithful`. Per di più,
nelle misure di Lanham e colleghi (2023) la fedeltà del ragionamento esplicito
tende a diminuire al crescere della scala del modello, sulla maggior parte dei
compiti provati {cite}`lanham2023faith`.

Queste due misure riguardano modelli che non ragionano a lungo. Sui modelli di
ragionamento, Chen e colleghi (maggio 2025) trovano che la traccia ammette di
aver usato un suggerimento nascosto nel prompt almeno nell’1% dei casi in cui
il modello lo usa, ma spesso in meno del 20% {cite}`chen2025reasoning`. Delle
tre componenti della traccia, le azioni e le osservazioni sono verificabili,
perché è il runtime a eseguirle e a registrarle; i pensieri vanno letti come
indizi.

`````

## Imparare dai propri errori: la riflessione

Un ciclo ReAct termina in due modi: con la risposta, oppure a mani vuote,
quando i passi concessi si esauriscono o la strada imboccata non conduce da
nessuna parte. Nel secondo caso la cosa più ovvia è riprovare da capo, ma con
la stessa richiesta il nuovo tentativo non conserva nulla di ciò che è andato
storto. Con una decodifica deterministica è identico al primo; con una
decodifica campionata è un altro tiro di dadi, che può ripetere lo stesso
errore.

Nel 2023 Noah Shinn e colleghi propongono un rimedio, **Reflexion**
{cite}`shinn2023reflexion`: dopo un fallimento l'agente si ferma, descrive a
parole che cosa è andato storto e poi riprova con quella critica sotto gli
occhi.

`````{tab} Elementare

Un buon studente, dopo un compito andato male, non lo rifà allo stesso modo:
rilegge l'errore e se lo spiega a parole, «ho sbagliato perché ho applicato la
formula prima di convertire le unità; la prossima volta converto per prima
cosa». Quella frase, annotata a margine, alla prova successiva vale più di
mille esercizi ripetuti a testa bassa, perché tiene il nuovo tentativo
lontano dallo stesso scoglio.

Reflexion dà all'agente lo stesso margine per gli appunti. Quando un tentativo
fallisce, il modello genera una breve auto-critica in linguaggio naturale (la
sua «memoria verbale» degli errori) e la aggiunge al contesto del tentativo
successivo. Nella rete non cambia nemmeno un peso: cambia soltanto ciò che il
modello *legge* prima di riprovare. Eppure spesso basta, perché l'errore che
prima era invisibile ora è scritto nero su bianco all'inizio della pagina.
Rileggere il compito sbagliato senza spiegarsi l'errore aiuta meno: a fare la
differenza è la frase che dice perché si è sbagliato. Sul margine c'è
posto per poche note, di solito da una a tre, e le più vecchie si cancellano.

A dire che il compito è andato male, però, deve essere qualcun altro: il
professore, che segna gli errori in rosso e non ha interesse a essere gentile.
Uno studente che si corregge il compito da solo rischia di considerare giusto
ciò che ha sbagliato, e allora la nota a margine lo porta fuori strada.

`````

`````{tab} Superiore

Shinn e colleghi chiamano il metodo *verbal reinforcement learning*: invece di
aggiornare i parametri con un gradiente, usa come segnale di rinforzo un
testo. Il ciclo prevede tre ruoli. L’*attore* (il modello ReAct) tenta il
compito. Il *valutatore* assegna un esito al tentativo (una ricompensa, il
superamento o meno di test, il raggiungimento dell'obiettivo). Il *modulo di
auto-riflessione*, infine, legge la traccia fallita e il suo esito, e produce
una critica verbale del tipo «l'azione X non ha dato il risultato atteso,
conviene provare Y». La
critica finisce in una **memoria episodica**, che viene anteposta al contesto
del tentativo successivo e conserva soltanto le ultime $\Omega$ riflessioni
(di solito da una a tre), per restare nella finestra di contesto.

Il confronto che isola il contributo della riflessione non è con il tentativo
senza memoria, ma con la sola memoria della traiettoria fallita, senza
critica: su cento domande di HotpotQA la riflessione aggiunge circa otto
punti assoluti.

Le cifre sui compiti di programmazione, ottenute con GPT-4, vengono
dall'articolo originale (2023), e gli autori non offrono garanzie: tutto
dipende da quanto il modello sa valutarsi {cite}`shinn2023reflexion`. La
misura è il *pass@1*, cioè la quota di problemi risolti con l'unica soluzione
consegnata alla fine. Il ciclo interno si basa su test che il modello scrive
da sé, e non sui test veri del banco di prova: per questo la soluzione conta
come unico tentativo, e si può ancora parlare di *pass@1*. Iterare
l'auto-critica senza modificare i pesi migliora il risultato quasi ovunque:
su HumanEval in Python sale da $0{,}80$ a $0{,}91$. Fa eccezione MBPP in
Python, dove scende da $0{,}80$ a $0{,}77$: fra i banchi di prova e i
linguaggi provati, è l'unico caso in cui il metodo perde.

Il guadagno dipende da chi fa da giudice, e in quegli esperimenti di
programmazione il *valutatore* che dice «hai sbagliato» non è un giudice
esterno: è una batteria di test generata dal modello stesso. Gli autori
dichiarano che questa batteria può promuovere una soluzione sbagliata (tutti
i test passano su un programma errato) o bocciarne una giusta. Il primo
errore è il più grave dei due, perché l'agente consegna la soluzione e smette
di cercare. Con questo errore gli autori spiegano l'unica perdita: su MBPP i
test auto-prodotti promuovono un programma sbagliato nel $16{,}3\%$ dei casi,
contro l’$1{,}4\%$ di HumanEval. È un'ipotesi con cui commentano il
risultato, e non una dimostrazione: sullo stesso banco di prova, in un altro
linguaggio, i falsi positivi sono altrettanti, e lì il metodo guadagna.
Una batteria di test di questo tipo fornisce un segnale d'esito, ma
auto-prodotto, ed è il caso in cui l'auto-critica ha meno appoggio.

`````

In generale, [l'auto-critica non è auto-correzione garantita, e tutto dipende
da chi dice all'agente che ha sbagliato]{.pt-matita}. La riflessione funziona
bene quando il verdetto viene dall'esterno ed è affidabile: test scritti da
qualcun altro che passano o falliscono, un risultato numerico verificabile,
un obiettivo raggiunto o mancato nell'ambiente. I test di progetto di
SWE-bench sono un buon esempio, perché nessuno li ha scritti per compiacere
l'agente. In questi casi la critica ha un appiglio solido. Nemmeno i test di
un progetto, però, bastano sempre: fra i successi di un sistema del 2024,
SWE-bench+ trova che il 31% ha superato i test perché erano troppo deboli per
accorgersi dell'errore {cite}`aleithan2024swebenchplus`.

Quando invece l'unico giudice è il modello stesso, senza alcun riscontro dal
mondo, quell'appiglio manca: un modello convinto di una risposta sbagliata
tende a produrre auto-critiche che *confermano* l'errore, e può perfino
peggiorare una risposta che era corretta, «correggendola» verso il falso.
Huang e colleghi {cite}`huang2024selfcorrect` lo misurano sui problemi di
ragionamento: chiedere al modello di rivedere la propria risposta senza alcun
riscontro esterno (l'auto-correzione che chiamano *intrinseca*) lascia
invariata la quota di risposte giuste, oppure la abbassa.

## Un agente giocattolo, in Python

Il modo più semplice di mettere insieme i componenti è scrivere un mini-agente
ReAct in puro Python, che si esegue senza connessione a internet e senza
installare niente. La memoria dell'agente è la **traccia**: l'elenco di quello
che è successo finora, con un blocco per ogni iterazione (che cosa è stato
chiesto, che cosa è tornato).

Per isolare il *ciclo*, si sostituisce il modello con un **LLM finto**: poche
righe di regole scritte a mano che, data una traccia, producono sempre lo
stesso `Thought` e la stessa `Action` (il comportamento è deterministico). Gli
strumenti invece sono reali: una calcolatrice che valuta un'espressione
aritmetica in modo sicuro e uno strumento `cerca` che legge una voce da un
archivio.

La calcolatrice è la parte più lunga del codice, perché `eval`, la via più
breve in Python, eseguirebbe qualunque cosa il modello scriva, e non soltanto
un calcolo. Il codice legge invece l'espressione come albero sintattico, con
il modulo `ast`, la calcola accettando soltanto gli operatori in elenco e
respinge ogni altra cosa con un messaggio che spiega che cosa non andava. Il
principio vale per la sicurezza di ogni agente: [l'output del modello è un
input non fidato, e si tratta come il testo di uno sconosciuto]{.pt-matita}.

```python
import ast
import operator

# --- due strumenti reali ---

# operatori ammessi: un mini-interprete sicuro, niente eval()
_OP = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.USub: operator.neg,
}

def _operatore(op):
    """Un operatore fuori elenco esce di qui con un errore leggibile."""
    if type(op) not in _OP:
        raise ValueError(f"operatore non ammesso: {type(op).__name__}")
    return _OP[type(op)]

def _valuta(nodo):
    if isinstance(nodo, ast.Constant):        # un numero, e solo un numero
        numero = isinstance(nodo.value, (int, float))
        if not numero or isinstance(nodo.value, bool):   # in Python True e' 1
            raise ValueError("ammessi solo numeri")
        return nodo.value
    if isinstance(nodo, ast.BinOp):           # a operatore b
        return _operatore(nodo.op)(_valuta(nodo.left), _valuta(nodo.right))
    if isinstance(nodo, ast.UnaryOp):         # -a
        return _operatore(nodo.op)(_valuta(nodo.operand))
    raise ValueError("espressione non ammessa")

def calcola(espressione):
    """Valuta un'espressione aritmetica in modo sicuro (senza eval)."""
    return _valuta(ast.parse(espressione, mode="eval").body)

# un piccolo archivio: la memoria esterna che il modello non ha nei pesi
ARCHIVIO = {
    "attention is all you need": "2017",
    "gpt-3": "2020",
    "react": "2022",
}

def cerca(chiave):
    """Cerca un fatto nell'archivio; restituisce sempre una stringa."""
    return ARCHIVIO.get(chiave.lower().strip(), "non trovato")

STRUMENTI = {"calcola": calcola, "cerca": cerca}
```

La prima voce dell'archivio è quella su cui verterà la domanda rivolta
all'agente: *Attention Is All You Need* è l'articolo che nel 2017 ha
presentato l'architettura descritta nel {doc}`capitolo sui Transformer
</Transformers/overview>`.

L'agente è composto da tre funzioni. `llm_finto` legge la traccia e
restituisce il pensiero e l'azione da compiere, dove l'azione è una coppia
formata dal nome dello strumento e dall'argomento. `esegui_strumento` fa
eseguire l'azione e, se lo strumento segnala un errore (un calcolo scritto
male, una divisione per zero, uno strumento che non esiste), lo trasforma in
un'osservazione invece di fermare tutto: il modello la leggerà all'iterazione
successiva e deciderà che cosa fare. `esegui_agente`, infine, è il ciclo che
alterna decisione ed esecuzione. La struttura è quella di un agente reale,
con la sola differenza che qui il «modello» è una regola scritta a mano.

```python
# --- l'LLM finto: deterministico, a regole ---

def llm_finto(traccia):
    """Data la traccia finora, emette (pensiero, azione, argomento).
    Un vero LLM genererebbe questo testo; qui lo decide una regola."""
    # quasi sempre basta l'ultima osservazione; solo l'ultimo ramo torna
    # indietro a prendere l'anno. Un LLM vero rilegge tutta la traccia.
    ultima = traccia[-1]["osservazione"] if traccia else None
    if ultima is None:
        return ("Non conosco a memoria l'anno del paper: lo cerco.",
                "cerca", "attention is all you need")
    if ultima == "non trovato":     # la ricerca a vuoto: non si inventa
        return ("L'archivio non ha quella voce, e a memoria non la so.",
                "Answer", "non lo so")
    if ultima.startswith("errore"):  # lo strumento ha protestato
        return ("Lo strumento ha dato errore: non tiro a indovinare.",
                "Answer", "non lo so")
    if ultima == "2017":
        return ("Il paper è del 2017. Calcolo quanti anni fa, dal 2026.",
                "calcola", "2026 - 2017")
    anno = traccia[0]["osservazione"]   # l'anno viene dalla ricerca, non da qui
    return (f"Il calcolo dice {ultima}: ho tutto per rispondere.",
            "Answer", f"'Attention Is All You Need' è del {anno}: "
                      f"{ultima} anni fa nel 2026.")

# --- il ciclo dell'agente ---

def esegui_strumento(nome, argomento):
    """Un errore dello strumento non ferma il ciclo: diventa l'osservazione."""
    if nome not in STRUMENTI:
        return f"errore: strumento sconosciuto {nome!r}"
    try:
        return str(STRUMENTI[nome](argomento))
    except Exception as e:          # conto malformato, divisione per zero...
        return f"errore: {e}"

def esegui_agente(domanda, max_passi=5):
    print(f"Domanda: {domanda}\n")
    traccia = []
    for _ in range(max_passi):
        pensiero, azione, argomento = llm_finto(traccia)   # il modello "ragiona"
        print(f"Thought: {pensiero}")
        if azione == "Answer":                             # fine del loop
            print(f"Answer: {argomento}")
            return argomento
        print(f"Action: {azione}[{argomento}]")
        osservazione = esegui_strumento(azione, argomento)   # il sistema agisce
        print(f"Observation: {osservazione}\n")
        traccia.append({"azione": azione, "argomento": argomento,
                        "osservazione": osservazione})      # torna nel contesto
    print("(limite di passi raggiunto)")

esegui_agente("In che anno è uscito 'Attention Is All You Need' "
              "e quanti anni fa è, nel 2026?")
```

```text
Domanda: In che anno è uscito 'Attention Is All You Need' e quanti anni fa è, nel 2026?

Thought: Non conosco a memoria l'anno del paper: lo cerco.
Action: cerca[attention is all you need]
Observation: 2017

Thought: Il paper è del 2017. Calcolo quanti anni fa, dal 2026.
Action: calcola[2026 - 2017]
Observation: 9

Thought: Il calcolo dice 9: ho tutto per rispondere.
Answer: 'Attention Is All You Need' è del 2017: 9 anni fa nel 2026.
```

L'esecuzione stampa la traccia completa: i tre `Thought`, le due chiamate agli
strumenti con le rispettive `Observation` e la risposta finale. Il ciclo compie
tre iterazioni ({numref}`fig-ciclo-agente`): nelle prime due si susseguono i
tre passi (pensiero, azione, osservazione), mentre nella terza il modello
risponde senza usare strumenti. A cambiare da un'iterazione all'altra è il
contesto, cioè il testo che il modello legge prima di scegliere l'azione
successiva: a ogni iterazione il contesto si allunga di un blocco, con la
chiamata fatta e la sua risposta.

```{figure} ../figures/ciclo-agente.svg
:name: fig-ciclo-agente
:alt: "A sinistra il ciclo di un agente: tre caselle collegate in cerchio, pensa (Thought), agisce (Action) e osserva (Observation). L'evidenziazione gira di casella in casella: il modello pensa, chiama uno strumento, il sistema lo esegue e il risultato torna indietro. Al centro un contatore arriva all'iterazione 3 di 5. Alla terza iterazione il modello non chiama nessuno strumento: un ramo scende fuori dal cerchio verso la risposta finale, cioè che il paper è del 2017 e sono 9 anni fa nel 2026. A destra la colonna del contesto si allunga di un blocco a ogni iterazione: prima la sola domanda, poi la ricerca con la sua osservazione 2017, poi il calcolo con la sua osservazione 9, e una barra verticale accanto cresce insieme a loro fino a tre blocchi."
:width: 100%

La stessa iterazione, eseguita tre volte. A sinistra i passi che si ripetono;
a destra il testo che il modello rilegge prima di decidere, che a ogni
iterazione si allunga di un blocco. Alla terza iterazione non serve alcuno
strumento e l'agente esce dal ciclo con la risposta: è uno dei due modi in cui
un ciclo termina, e l'altro è il limite di passi.
```

Poiché la traccia è prodotta da regole, non dice niente su come si
comporterebbe un modello vero: serve invece a mostrare la struttura del
ciclo. Il «modello» propone una mossa, il sistema la esegue con uno strumento
vero, e ciò che torna entra nella traccia dell'iterazione successiva. Se
sostituisci `llm_finto` con un vero LLM, e a ogni iterazione gli passi la
traccia accumulata e il catalogo degli strumenti, ottieni l'ossatura
essenziale del ciclo che muove gli assistenti capaci di navigare il web,
eseguire codice e interrogare un archivio di dati.

Nei sistemi reali la parte più estesa è la gestione dei guasti, che riguarda
tre punti. Il primo è la chiamata malformata, cioè non conforme al formato
concordato, che l'agente giocattolo gestisce in piccolo restituendo l'errore
come osservazione. Il secondo è l'agente che si blocca e ripete la stessa
azione senza fine, e che va riconosciuto e interrotto. Si dice anche che
l'agente «entra in loop», con la parola inglese che indica il ciclo. Un ciclo
diventa infinito quando non ha una condizione d'arresto, e nell'agente
giocattolo questa condizione è `max_passi`. Il terzo punto è la scelta degli
strumenti da concedere, perché l'agente li userà. Il testo che uno strumento
restituisce entra nel contesto come qualunque altro testo, e può contenere
istruzioni scritte da un terzo ({doc}`prompt injection indiretta
</AIResponsabile/sicurezza-llm>`). Per questo i permessi di un agente si
concedono in base al compito, e non per comodità.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello, da solo, conosce soltanto il testo su cui è stato addestrato:
  non sa l'ora, sbaglia i conti lunghi e ignora quello che è successo dopo.
  Il tool use gli dà le mani: invece di rispondere d'istinto, riempie il
  modulo di uno strumento e lo consegna al programma che lo ospita. Il
  programma esegue la richiesta e gli riporta il risultato, che il modello
  ritrova al passo successivo.
- Ogni strumento si presenta con un modulo, che dice come si chiama, a che
  cosa serve e che cosa bisogna scriverci perché funzioni. Il modello impara a
  scegliere lo strumento giusto e a riempire bene il modulo. Toolformer
  {cite}`schick2023toolformer` lo impara perfino da solo, come il ragazzo che
  scopre quando gli conviene usare la calcolatrice: prova a inserire una
  chiamata qua e là e tiene quelle che lo aiutano a indovinare meglio le
  parole successive.
- Quando i sistemi esterni da collegare diventano venti, riscrivere il
  catalogo per ciascuno non è più praticabile, e ci si accorda su un modo
  unico di chiedere «che strumenti hai?» ed «esegui questo». Un accordo del
  genere si chiama protocollo, la stessa idea che permette a due computer che
  non si sono mai visti di scambiarsi una pagina web; per gli strumenti di un
  modello il più diffuso è MCP, presentato da Anthropic nel 2024. A usarlo è
  l'applicazione che ospita il modello, non il modello stesso; e la scheda con
  cui uno strumento si presenta, scritta da chi lo fornisce, va letta con
  sospetto.
- ReAct {cite}`yao2023react` è il metodo del detective che ragiona a voce
  alta: penso → chiedo → scopro, e si ricomincia (è lo stesso ciclo
  dell'agente, raccontato a partire dal pensiero). Le allucinazioni, cioè i
  fatti che il modello inventa e afferma con sicurezza, calano molto senza
  sparire, perché ogni passo si appoggia a qualcosa che è stato trovato; in
  cambio il ragionamento si irrigidisce, e nasce un modo nuovo di sbagliare,
  la ricerca che non trova niente di utile.
- Reflexion {cite}`shinn2023reflexion` è l'appunto a margine dello studente:
  dopo un fallimento l'agente scrive a parole che cosa è andato storto e
  riprova leggendo quella nota. Dentro la rete non cambia niente; cambia
  soltanto quello che l'agente legge prima di ricominciare.
- Limiti: l'appunto a margine aiuta quando qualcuno o qualcosa dall'esterno
  dice «giusto» o «sbagliato»; se a giudicare è soltanto il modello stesso,
  può convincersi di avere ragione quando ha torto, e perfino rovinare una
  risposta che era corretta.
- Il ciclo dell'agente (osserva, ragiona, agisci, ripeti fino alla risposta) è
  lo stesso nel mini-agente di poche decine di righe e negli assistenti che
  navigano il web ed eseguono codice. A distinguere i sistemi veri è tutto il
  lavoro necessario a rendere il ciclo robusto quando qualcosa va storto.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un LLM, da solo, non sa l'ora, sbaglia i calcoli lunghi se non ne scrive i
  passaggi e ignora ciò che è successo dopo l'addestramento. Con il tool use,
  invece di rispondere, emette una chiamata strutturata a uno strumento; il
  sistema la esegue, e il risultato rientra nel contesto. Se la chiamata non
  rispetta lo schema, si restituisce l'errore come osservazione oppure si usa
  il decoding vincolato, che garantisce la forma (salvo troncamenti) ma non il
  contenuto.
- Ogni strumento è descritto da uno schema (nome, descrizione, argomenti
  tipati in JSON Schema: `type`, `properties`, `required`). Alla capacità di
  sceglierlo e di compilarne gli argomenti si arriva in due modi, addestrando
  il modello su tracce di chiamate già eseguite oppure mostrandogliene alcune
  nel prompt, e l'addestramento la rende più affidabile. Toolformer
  {cite}`schick2023toolformer` impara *da solo*, con l'auto-supervisione,
  dove conviene chiamare un'API: tiene le chiamate che riducono la
  cross-entropia pesata sui cinque token a partire dal punto della chiamata.
  Non sa però comporre gli strumenti in catena, che è il problema affrontato
  da ReAct, proposto qualche mese prima.
- Un protocollo è un accordo su come chiedere a un sistema esterno quali
  strumenti offre e come farglieli eseguire, e serve quando i sistemi da
  collegare sono molti: con $N$ applicazioni e $M$ sistemi riduce le
  integrazioni da $N \cdot M$ a $N + M$. Il più diffuso è MCP (Anthropic,
  novembre 2024; dal dicembre 2025 affidato a una fondazione della Linux
  Foundation): messaggi JSON-RPC fra *host*, *client* e *server*, strumenti
  scoperti con `tools/list` e invocati con `tools/call`, descrizioni da
  trattare come non fidate se non lo è il server.
- ReAct {cite}`yao2023react` intreccia in un ciclo Thought → Action →
  Observation, in cui il pensiero è un'azione in $\mathcal{T}$ che cambia
  soltanto il contesto (senza pensieri, su ALFWorld, si scende dal 71% al 45%).
  Le osservazioni àncorano il ragionamento a fatti reali, e le allucinazioni
  crollano senza sparire (6% di risposte giuste con fatti inventati). Sui
  compiti di conoscenza si tratta di un compromesso, e non di un guadagno
  netto: fra le traiettorie fallite esaminate a mano, cinquanta per metodo, gli
  errori di ragionamento passano dal 16% della sola catena di pensiero al 47%,
  e si aggiunge il fallimento della ricerca a vuoto. La traccia è
  ispezionabile, ma non per questo fedele
  {cite}`turpin2023unfaithful, lanham2023faith`: contano le azioni, non i
  pensieri.
- Reflexion {cite}`shinn2023reflexion` aggiunge una memoria verbale degli
  errori, che conserva le ultime critiche, da una a tre: dopo un fallimento
  l'agente formula un'auto-critica a parole e riprova leggendola, senza
  modificare i pesi. Rispetto alla sola memoria del tentativo fallito, la
  critica vale circa otto punti su HotpotQA.
- Limiti: l'auto-critica non è auto-correzione garantita. Aiuta
  quando c'è un esito esterno affidabile (test scritti da altri, risultato
  verificabile); con un giudice auto-prodotto, o con il solo giudizio del
  modello, può confermare l'errore o peggiorare una risposta giusta.
- Il ciclo dell'agente (osserva, ragiona, agisci, ripeti fino alla risposta)
  è la stessa ossatura nel mini-agente di poche decine di righe e negli
  assistenti che navigano il web ed eseguono codice; a distinguerli è la
  robustezza costruita attorno al ciclo.
```

`````
