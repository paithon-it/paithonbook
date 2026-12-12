---
titolo_ricerca: "Agenti AI: quando i modelli linguistici agiscono"
descrizione: "Che cos'è un agente AI: dal completare un testo all'agire, com'è
  fatto il suo ciclo, perché funziona adesso e come lo si misura, con
  SWE-bench."
---
# Agenti: quando i modelli linguistici agiscono

```{image} ../figures/aperture/agenti.png
:class: pt-apertura only-light
:width: 100%
:alt: Una chiave inglese che fa girare un ingranaggio.
```

```{image} ../figures/aperture/agenti-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una chiave inglese che fa girare un ingranaggio.
```

Rispondere bene a una domanda e portare a termine un lavoro sono due compiti
diversi, e la distanza fra i due si misura con un banco di prova,
**SWE-bench** {cite}`jimenez2024swebench`. Il banco raccoglie 2.294
segnalazioni di errore, tratte da dodici progetti open source scritti in
Python: sono le *issue* che gli utenti inviano agli autori di un programma. Al
sistema da valutare si consegnano la segnalazione e il codice del progetto, e
il sistema deve produrre la correzione.

A giudicare la correzione sono i **test** del progetto, gli stessi che a suo
tempo avevano verificato quella scritta da uno sviluppatore. I test sono di due
tipi: i primi falliscono finché l'errore c'è e passano quando è stato corretto;
i secondi passavano già e devono continuare a passare, così che la correzione
non guasti altre parti del programma. Il sistema non vede nessuno di questi
test, e la segnalazione conta come risolta solo se la correzione li supera
tutti.

Un compito simile non si porta a termine con un solo completamento di testo,
per quanto scorrevole: bisogna trovare i file giusti, provare una modifica,
leggere il messaggio d'errore e correggerla. Nell'articolo che presentava il
banco, uscito nell'ottobre 2023, il migliore dei modelli provati, Claude 2,
risolveva l’1,96% delle segnalazioni.

Anche questa misura, benché affidata ai test, va presa con cautela, come mostra
la {doc}`sezione sul valutare un agente </Agenti/architetture-e-valutazione>`:
chi ha riletto a mano i successi del sistema che nel 2024 guidava la classifica
ha trovato che una parte consistente non corrispondeva a una vera correzione.

Che un modello possa agire si è già visto nella {doc}`sezione sul passaggio
dalla percezione all'azione </VisioneLinguaggio/vedere-quel-che-non-ce>`. Lì il
modello comanda un braccio robotico scrivendone i movimenti come token, e il
braccio interviene fisicamente nel mondo. Chi fissa l'obiettivo, però, è
qualcun altro («prendi la tazza»).

Fra il 2023 e il 2024 si diffondono i sistemi che decidono da sé quando
interrompere la scrittura per cercare informazioni o compiere un'azione. Questi
sistemi cercano sul web una notizia di ieri, eseguono un frammento di codice per
controllare che funzioni, compilano un modulo, prenotano, propongono la
correzione di un programma reale. Sono gli agenti, gli stessi che SWE-bench
mette alla prova.

Come nel {doc}`capitolo sui Transformer </Transformers/overview>`, per modello
si intende la rete che, dato un testo, ne predice la continuazione. Un
**agente** è un *sistema* costruito attorno a un modello: un programma che
osserva l'ambiente, fa scegliere al modello l'azione successiva, la esegue, ne
osserva l'esito e ricomincia. L'ambiente è tutto ciò su cui l'agente può
intervenire e da cui riceve informazioni: pagine web, file di un computer,
servizi a cui si può inviare una richiesta.

Il modello si limita a scegliere l'azione. Tutto il resto spetta al programma,
che prepara il **contesto**, esegue l'azione scelta, ne raccoglie l'esito e
decide quando fermarsi. Il contesto è il testo che il modello legge prima di
scegliere: la richiesta, le azioni già compiute e i loro esiti.

In questo capitolo vediamo come si passa dal completare un testo all'agire, da
quali componenti è formato un agente, perché i modelli linguistici lo rendono
possibile solo ora e da quali sistemi più antichi discende.

## Dal completare testo all'agire

Il primo passo oltre il modello da solo è stato piccolo: affiancargli un
archivio in cui cercare, come racconta la sezione
{doc}`«Cercare per rispondere» </Transformers/rag>`. La
{numref}`fig-rag-lewis` riproduce lo schema con cui Lewis e colleghi
presentarono questo sistema.

```{figure} ../figures/rag-lewis-2020.svg
:name: fig-rag-lewis
:alt: "Schema del RAG originale, da sinistra a destra: la domanda dell'utente entra in un cercatore, che pesca in un archivio ricavato da Wikipedia (una fila di riquadri, ventun milioni di brani) e ne tira fuori i pochi più pertinenti, disegnati come una seconda fila di riquadri; da lì una freccia risale a chi scrive la risposta, il generatore, al quale arriva anche una freccia diretta dal cercatore. Le due sigle in etichetta, DPR e BART, sono i due modelli usati nell'articolo originale. In fondo al disegno: la risposta è condizionata insieme dalla domanda e dai passaggi recuperati."
:width: 96%

Lo schema ha tre parti: il retriever, che interroga l'archivio; l'archivio
stesso, che nell'articolo è formato da ventun milioni di brani di Wikipedia; il
generatore, che scrive la risposta. La domanda entra da sinistra, passa per il
retriever e arriva al generatore insieme ai pochi brani che il retriever ha
selezionato, i primi $k$ della sua classifica. Le due sigle del disegno, DPR e
BART, sono i nomi dei due modelli che l'articolo usa per cercare e per
scrivere. Così la conoscenza non sta più tutta dentro il modello.
```

La sigla RAG sta per *Retrieval-Augmented Generation*, generazione aumentata
dal recupero {cite}`lewis2020retrieval`. Prima di scrivere la risposta, il
sistema recupera da un archivio i brani pertinenti alla domanda e li inserisce
nel contesto del modello. La sequenza delle operazioni, però, è fissa: il
sistema cerca sempre, una volta sola, e poi scrive. [Un agente si distingue
perché è il modello a decidere se e quando cercare]{.pt-matita}.

Ciò che un modello sa è contenuto nei suoi pesi, che l'addestramento fissa e
che restano invariati finché lo si usa: è la sua *memoria parametrica*, e
aggiornarla richiede un nuovo addestramento. La RAG, invece, sposta una parte
della conoscenza in un archivio esterno, una memoria non parametrica, che si
corregge e si aggiorna senza toccare i pesi.

Per agire, il completamento di testo non basta: servono più mosse in sequenza,
ciascuna scelta in base all'esito della precedente. Ad esempio, comprare un
biglietto significa cercare i treni, confrontare gli orari, scegliere, pagare,
ricevere la conferma e, se il treno scelto risulta pieno, tornare indietro e
riprovare. Una risposta scritta in una sola generazione non può contenere
questo ritorno indietro, perché quando il modello scrive la risposta l'esito
delle mosse non esiste ancora.

Questa alternanza fra una mossa, il suo esito e la mossa seguente, decisa alla
luce di quell'esito, è il **ciclo** dell'agente.

`````{tab} Elementare

Un **consulente** ti dà consigli a parole: «per andare a Milano ti conviene il
treno delle 9, poi prenota un hotel in centro». Il consiglio è ottimo, ma il
lavoro resta tutto a te: sei tu che apri il sito, inserisci le date e paghi. Un
**assistente**, invece, agisce: telefona, prenota, compila il modulo e ti mette
in mano il biglietto. Ha la stessa testa del consulente, e in più ha le mani.

Costruire un agente vuol dire trasformare il consulente in un assistente. Il
modello resta il cervello, che sa che cosa andrebbe fatto, ma attorno gli
mettiamo delle mani (gli strumenti) e un metodo di lavoro: fare una mossa,
guardare com'è andata, decidere la successiva.

Il metodo si basa su un elenco, in cui l'assistente annota tutto nell'ordine in
cui succede: «ho telefonato all'albergo, era pieno; ho provato quello accanto,
ha una stanza libera». Prima di ogni telefonata rilegge l'elenco dall'inizio,
perché solo lì è scritto a che punto è arrivato. Si ferma in due casi: quando ti
mette in mano il biglietto, oppure quando le telefonate sono diventate troppe,
e allora torna da te a mani vuote invece di andare avanti all'infinito.

Del lavoro in corso l'assistente sa soltanto ciò che è scritto nell'elenco. Se
l'elenco diventa troppo lungo e lui lo riduce a un riassunto, non sa più ciò
che ha cancellato: alla telefonata successiva decide in base a quello che è
rimasto.

Se l'assistente lavora male non lo rimandi a scuola: gli spieghi come vuoi che
lavori («prima il preventivo, poi la prenotazione»), e il giorno dopo si
comporta in un altro modo. Ciò che sa è rimasto esattamente quello di prima.

`````

`````{tab} Superiore

Formalmente, un agente è un ciclo di controllo (**osserva → ragiona → agisci →
osserva**) in cui il modello svolge il ruolo di *policy*. Dato il contesto
$s_t$, la policy campiona l'azione, $a_t \sim \pi_\theta(\cdot \mid s_t)$, dove
$\theta$ indica i pesi del modello. La nozione di policy è quella del capitolo
sul reinforcement learning. Qui, tuttavia, lo «stato» è una sequenza di testo,
il contesto accumulato (la richiesta, le mosse compiute, i loro risultati), e
l’«azione» è di solito l'invocazione di uno strumento oppure la risposta finale.

Il contesto $s_t$ non è lo stato del mondo, che l'agente non vede, ma la storia
di ciò che l'agente ha osservato e fatto. Il problema è quindi un {doc}`POMDP
</ReinforcementLearning/mdp-valore>`, nel quale la storia completa è
sufficiente per decidere, purché rientri nella finestra di contesto. Quando il
contesto viene troncato o riassunto, come nella {doc}`sezione sul contesto
</Agenti/context-engineering>`, questa proprietà viene meno, e la policy decide
su un riassunto della storia.

Nella classificazione di Russell e Norvig {cite}`russell2020artificial`
l'ambiente è inoltre sequenziale (un'azione può modificare ciò che segue),
dinamico (può cambiare mentre l'agente decide) e non deterministico (la stessa
richiesta può restituire risultati diversi).

Il ciclo, a ogni passo, procede così:

1. il sistema fornisce al modello lo stato $s_t$ (il contesto);
2. il modello genera un'azione $a_t$, per esempio «cerca sul web *X*»;
3. il *runtime* (il codice che circonda il modello) esegue $a_t$ e produce
   un'osservazione $o_t$ (i risultati);
4. si aggiorna lo stato, $s_{t+1} = s_t \oplus a_t \oplus o_t$, e si ricomincia,

dove $\oplus$ indica la concatenazione al contesto. Il ciclo termina quando il
modello emette un'azione speciale di «risposta finale» o quando si raggiunge un
limite di passi.

La differenza fondamentale rispetto al reinforcement learning classico riguarda
l'ottimizzazione: chi costruisce l'agente, di norma, non ottimizza $\theta$. La
policy è un modello di linguaggio già addestrato: il post-training, spesso
condotto con ricompense ed episodi, gli ha insegnato a seguire istruzioni e a
usare strumenti. Qui il suo comportamento si governa con istruzioni in
linguaggio naturale: non si aggiornano i pesi, si scrive il *prompt*.

`````

Al ciclo si aggiunge spesso un'istruzione che chiede al modello di «ragionare
ad alta voce» prima di agire: il modello scrive il proprio ragionamento, ad
esempio *«prima di correggere devo capire quale parte del programma ha
segnalato l'errore»*, e solo dopo sceglie l'azione. Questo ragionamento scritto
si chiama *chain-of-thought* (catena di pensiero) {cite}`wei2022chain`, e il
capitolo sui Transformer ha mostrato che fa salire il numero di risposte giuste
nei problemi che richiedono più passaggi.

Il guadagno, però, è più circoscritto di quanto si dica spesso. Una rassegna
dei risultati di oltre cento studi mostra che è concentrato sui compiti
matematici e simbolici, quelli in cui si manipolano numeri e regole (un
calcolo, un'espressione algebrica, un problema di logica), mentre negli altri
compiti è piccolo {cite}`sprague2025cot`.

In un agente, d'altra parte, la traccia scritta ha altre funzioni. Le hanno
elencate gli autori di una procedura chiamata ReAct, esaminando le tracce dei
loro esperimenti: scomporre l'obiettivo in un piano, estrarre da
un'osservazione la parte che serve, seguire i progressi e correggere il piano
quando qualcosa va storto {cite}`yao2023react`.

## L'anatomia di un agente

Al di là delle varianti, un agente ha quattro componenti, ciascuno con
problemi propri.

- Il **modello** legge il contesto e sceglie l'azione successiva. È il
  componente che decide; il resto è codice che lo circonda.
- Gli **strumenti** (in inglese *tool*) sono le funzioni che l'agente può far
  eseguire: una ricerca sul web, l'esecuzione di codice, la consultazione di un
  archivio di dati, la richiesta a un servizio esterno attraverso la sua
  **API** (*application programming interface*, l'insieme di richieste che un
  programma accetta da un altro). Grazie agli strumenti l'agente può leggere
  dati aggiornati e produrre effetti nel mondo.
- Il **ciclo di controllo** (in inglese *loop*) è il programma che alterna
  percezione e azione: passa il contesto al modello, esegue l'azione scelta,
  raccoglie il risultato e decide se continuare o fermarsi.
- La **memoria** è di due tipi. La memoria a breve termine è la finestra di
  contesto, cioè i token che il modello elabora in una volta, con tutto ciò che
  ha letto e scritto fino a quel momento. La finestra è finita, e ogni token che
  vi entra costa memoria del computer, tempo e denaro. La memoria a lungo
  termine è una memoria *esterna*, un archivio di documenti o di ricordi da cui
  si preleva ciò che serve.

```{figure} ../figures/agente-anatomia.svg
:name: fig-agente-anatomia
:alt: "Diagramma dell'anatomia di un agente: al centro il MODELLO (LLM); a sinistra la MEMORIA (contesto e memoria esterna), a destra gli STRUMENTI (web, codice, API), entrambi collegati al modello con frecce bidirezionali; in basso l'AMBIENTE. Due frecce curve chiudono il ciclo: osserva porta dall'ambiente al modello, agisci porta dal modello all'ambiente."
:width: 88%

Il disegno mostra il modello al centro, la memoria, gli strumenti e
l'ambiente, collegati dal ciclo di controllo. Il modello ragiona, usa gli
strumenti per agire sull'ambiente e la memoria per non ripartire ogni volta da
zero; il ciclo osserva → ragiona → agisci si ripete fino alla risposta.
```

Come mostra la {numref}`fig-agente-anatomia`, [il modello non agisce mai sul
mondo direttamente, ma attraverso gli strumenti]{.pt-matita}, e l'esito di ogni
azione rientra nel contesto come osservazione. Il punto più delicato è l'uso
degli strumenti (in inglese **tool use**): un modello che produce soltanto
testo deve comunque riuscire a far eseguire una funzione.

`````{tab} Elementare

Il modello, in realtà, non esegue niente: scrive un **bigliettino d'ordine**.
Un cuoco chiuso in cucina non può uscire in sala, e quando gli serve qualcosa
scrive un ordine su un foglietto («portami due uova») e lo passa a un
cameriere. Il cameriere va a prendere le uova, torna e le posa sul bancone. Il
cuoco non è mai uscito dalla cucina, eppure le uova sono arrivate.

Il cuoco, però, non può ordinare qualunque cosa: sulla parete c'è un cartello
con le cose che si possono chiedere e il modo di scriverle («uova, quante»).
Se un foglietto non segue il cartello, il cameriere non lo capisce e torna a
mani vuote.

Con un agente succede lo stesso. Il modello, invece delle uova, scrive
«cerca_sul_web(previsioni Roma domani)», e il cartello sulla parete è l'elenco
degli strumenti che gli abbiamo descritto. Non è lui a navigare: il programma
che gli sta attorno legge il foglietto, esegue la ricerca e gli riporta i
risultati. Al passo successivo il modello li ritrova nel contesto, come il
cuoco ritrova le uova sul bancone.

Il cameriere decide anche che cosa non fare: se sul foglietto c'è scritto
«svuota la cassa», non si muove, perché le chiavi della cassa le tiene lui e
non il cuoco. Allo stesso modo, in un agente è il programma, e non il modello,
a decidere che cosa viene eseguito.

Il bancone, infine, ha una dimensione limitata: i foglietti e tutto ciò che il
cameriere ha portato restano lì, e a fine serata non c'è più posto per
appoggiare niente. Il bancone del modello è la sua finestra di contesto, e ogni
chiamata la riempie un po’.

`````

`````{tab} Superiore

Dal punto di vista tecnico, una chiamata a uno strumento è **testo
strutturato** che il modello impara a produrre. Nel prompt si descrivono al
modello gli strumenti disponibili, indicando di ciascuno il nome, che cosa fa e
quali argomenti accetta, di solito con uno schema formale (spesso JSON). Quando
decide di usarne uno, il modello non esegue nulla: emette una stringa che
rappresenta la chiamata, per esempio

```text
cerca_sul_web(query="previsioni meteo Roma domani")
```

Il *runtime* dell'agente intercetta questa stringa, la interpreta, esegue la
funzione corrispondente nel codice ospite e aggiunge al contesto
l'osservazione (l'esito della funzione). Al passo successivo il modello
vede sia la propria richiesta sia la risposta, e prosegue il ragionamento.

Da questo meccanismo seguono due conseguenze pratiche, e la prima è una
separazione netta: il modello *propone*, il runtime *dispone*. L'esecuzione
effettiva, con i suoi permessi, i suoi limiti e i suoi controlli di sicurezza,
resta fuori dal modello, ed è in quel punto che si bloccano le azioni
pericolose.

La seconda conseguenza è che ogni chiamata è testo che entra e testo che esce,
e quindi occupa spazio nella finestra di contesto: un ciclo lungo la riempie in
fretta. Da questo problema parte la {doc}`sezione sul contesto
</Agenti/context-engineering>`.

`````

## Perché adesso

Tre dei quattro componenti di un agente (un'entità che decide, gli strumenti,
un ciclo che li mette in moto) non sono nuovi. Alla fine degli anni Sessanta,
allo Stanford Research Institute, il robot Shakey univa percezione,
pianificazione ed esecuzione, ed è considerato la prima realizzazione robotica
di un agente logico basato su obiettivi {cite}`russell2020artificial`.

Shakey osservava la stanza, pianificava le azioni con il pianificatore STRIPS
{cite}`fikes1971strips`, le eseguiva e ne sorvegliava l'esito, e rifaceva il
piano quando il mondo non era come previsto. Le sue regole e i suoi simboli
erano scritti a mano da un programmatore, perciò il robot non poteva
interpretare una consegna che nessuno avesse già tradotto in simboli.

Gli agenti *basati su LLM* (*large language model*) [nascono solo ora perché
questi modelli hanno acquisito da poco la capacità che a Shakey
mancava]{.pt-matita}: eseguire una consegna scritta in linguaggio naturale, come
la si scriverebbe a una persona, senza che nessuno debba programmarne i casi
uno per uno.

`````{tab} Elementare

Un tempo, per far usare uno strumento a un programma, dovevi scrivergli tu, riga
per riga, *quando* e *come* usarlo, e prevedere in anticipo ogni caso. Era come
istruire qualcuno che esegue gli ordini alla lettera e non capisce una parola
fuori dal copione.

Gli LLM di oggi, durante l'addestramento, hanno imparato a *seguire
istruzioni* scritte come le scriveresti a una persona: «hai a disposizione una
ricerca web; usala quando ti serve un'informazione che non conosci». Non devi
più programmare ogni caso: descrivi lo strumento e l'obiettivo, e il modello
capisce da sé quando conviene usarlo.

A questa capacità se ne aggiunge una seconda. Quando un commesso che conosce
già il mestiere comincia a lavorare in un negozio nuovo, gli lasci sul bancone
mezza pagina di istruzioni: «se chiedono una taglia che non c'è, guarda nel
magazzino di sotto», e in fondo un caso capitato ieri, con la sua soluzione.
Il commesso legge e lavora così fin da subito, senza un corso né un
apprendistato: quelle righe gli sono bastate.

Il modello è nella stessa situazione: ha imparato il mestiere prima, durante
l'addestramento, e quelle righe gli dicono soltanto come si lavora in questo
negozio. Senza l'addestramento a seguire istruzioni, nessun foglio sul bancone
basterebbe.

`````

`````{tab} Superiore

A rendere possibili gli agenti concorrono due proprietà, entrambe discusse nel
capitolo sui Transformer. La prima è l’*instruction tuning*, la fase di
post-training in cui il modello viene addestrato su coppie *istruzione → buona
risposta*. Così il modello impara a trattare una consegna in linguaggio
naturale come qualcosa da *eseguire*, non soltanto da continuare. La seconda è
l’*in-context learning*, la capacità, emersa con la scala, di adattarsi a un
compito descritto nel solo prompt, eventualmente con qualche esempio, senza
modificare i pesi.

Insieme, le due proprietà rendono *eseguibile* una consegna come «ecco gli
strumenti a tua disposizione, usali per raggiungere l'obiettivo», e il prompt
diventa la specifica del comportamento dell'agente.

`````

Il campo ha due limiti, e il primo è la sua giovane età. Gli agenti basati su
LLM evolvono rapidamente {cite}`xi2023rise`, manca una teoria che ne preveda il
comportamento, e le pratiche in uso sono procedure provate su casi particolari,
senza garanzia che funzionino altrove.

Il secondo limite è strutturale: lungo il ciclo gli errori si accumulano, e la
probabilità di non sbagliare mai diminuisce al crescere del numero dei passi.
Supponiamo che ogni passo sbagli con probabilità $p$ e che gli errori siano
indipendenti, cioè che sbagliare un passo non renda né più né meno probabile
sbagliare il successivo. Allora la probabilità di attraversare $n$ passi senza
errori è $(1-p)^n$.

Ad esempio, con $p = 0{,}1$ e $n = 10$ si ottiene $0{,}9^{10} \approx 0{,}35$:
su cento tentativi il primo passo ne lascia proseguire novanta, il secondo
ottantuno, il terzo circa settantatré, e dopo dieci passi ne restano
trentacinque. Ne segue che non basta riuscire in un passo: bisogna riuscire in
molti passi di seguito, ed è per questo che i compiti lunghi come quelli di
SWE-bench {cite}`jimenez2024swebench` sono difficili. L'ipotesi di
indipendenza è comoda ma poco realistica, e la {doc}`sezione sul valutare un
agente </Agenti/architetture-e-valutazione>` mostra che cosa cambia quando non
vale.

## Un antenato: i chatbot a regole

Un antenato più vicino agli assistenti di oggi si trova nei sistemi di dialogo.
I primi programmi capaci di sostenere una conversazione sono quelli della
sezione su
{doc}`dialogo e chatbot </NaturalLanguageProcessing/dialogo-chatbot>`. ELIZA,
negli anni Sessanta, rispondeva rigirando le parole dell'interlocutore secondo
schemi scritti a mano. GUS, del 1977, faceva l'agente di viaggio: conduceva la
conversazione con domande mirate, per riempire le caselle di un modulo
(*dove*, *quando*, *quanti*), e a modulo completo prenotava. I sistemi di
questo tipo si dicono *a frame*, e la loro memoria era il modulo compilato a
metà: l'unica informazione che conservavano da una battuta all'altra.

In senso lato, questi sistemi erano già agenti: avevano una percezione (l'input
dell'utente), delle azioni (le risposte e la prenotazione) e una regola che,
data la situazione, sceglieva l'azione successiva. Quella regola è la *policy*
(in italiano politica, nel senso di linea di condotta) del {doc}`capitolo sul
reinforcement learning </ReinforcementLearning/overview>`.

`````{tab} Elementare

[Il limite di quei sistemi era la rigidità]{.pt-matita}. Un assistente a moduli
fa benissimo ciò che è previsto: chiede dove, quando e quanti, e a modulo pieno
prenota. Una richiesta come «vorrei il finestrino, ma solo se il viaggio dura
più di tre ore» non trova nessuna casella, e l'assistente resta bloccato senza
sapere che cosa fare: un programmatore gli aveva scritto ogni comportamento,
uno per uno.

In cambio della rigidità, le caselle offrivano dei vantaggi. L'assistente non
poteva inventare niente, perché fuori dalle caselle non c'era dove scrivere; se
qualcosa andava storto, si vedeva quale casella era rimasta vuota; e alla fine
il biglietto c'era o non c'era, quindi sapevi se il lavoro era riuscito.

Oggi, al posto delle regole scritte a mano, arriva un impiegato che capisce le
parole. Il lavoro resta lo stesso (ascolta, decide, agisce), e l'impiegato
capisce la richiesta del finestrino, con la sua condizione sulle tre ore,
insieme a mille altre che nessuno aveva previsto.

Il prezzo è che l'impiegato ti dice «fatto» con la stessa faccia sicura sia
quando ha prenotato sia quando ha capito male. Inoltre, davanti alla stessa
richiesta fatta due volte di fila, può comportarsi in due modi diversi. Per
questo i due modi di lavorare convivono ancora: all'impiegato si lascia la
conversazione libera con il cliente, ma prima di pagare gli si fa comunque
compilare il modulo, casella per casella.

`````

`````{tab} Superiore

[Si passa da una policy scritta a mano a una policy espressa in
linguaggio]{.pt-matita}. Nei sistemi a frame la logica di controllo era una
macchina a stati esplicita: slot tipizzati, una domanda per ogni slot vuoto,
transizioni codificate da un ingegnere. Una macchina di questo tipo è robusta e
prevedibile (non inventa risposte, i suoi errori sono localizzabili, il suo
successo è misurabile), ma non può uscire dallo spazio degli stati previsto.

L'agente basato su LLM conserva la stessa struttura (uno stato, una policy,
delle azioni), ma al posto della macchina a stati la policy diventa un
modello di linguaggio orientato da un prompt. Lo spazio delle azioni si allarga
enormemente, e con esso la copertura dei casi non previsti; in cambio si perde
parte del controllo e della prevedibilità che rendevano affidabili i sistemi a
frame. La perdita non è trascurabile, e per questo i due approcci convivono
ancora: spesso un agente flessibile viene racchiuso in vincoli rigidi, per
recuperare parte di quelle garanzie.

Schluntz e Zhang (Anthropic, dicembre 2024) distinguono due tipi di sistema
{cite}`schluntz2024agents`. Nei *workflow* l'LLM e gli strumenti sono
orchestrati da percorsi di codice predefiniti; negli *agenti* è l'LLM a
dirigere dinamicamente il proprio processo e l'uso degli strumenti. Gli stessi
autori descrivono cinque schemi di workflow: concatenazione di prompt
(*prompt chaining*), instradamento (*routing*), parallelizzazione,
orchestratore con esecutori (*orchestrator-workers*) e valutatore con
ottimizzatore (*evaluator-optimizer*). La sezione {doc}`dal ciclo al grafo
</Harness/dal-ciclo-al-grafo>` mostra come si scrivono questi percorsi in un
grafo, con lo stato salvato a ogni passo.

`````

## Dal ciclo alla valutazione

Le quattro sezioni che seguono approfondiscono ciascuna una parte di quanto
descritto.

- {doc}`Il ciclo dell'agente </Agenti/agenti-e-tool-use>`: come un modello
  chiama gli strumenti e compone le azioni in sequenza (tool use, ReAct, la
  riflessione sugli errori), con il codice di un agente giocattolo.
- {doc}`RAG avanzato </Agenti/rag-avanzato>`: il recupero dei documenti giusti
  *prima* di rispondere, oltre la forma base già vista nel capitolo sui
  Transformer (riscrivere la domanda prima di cercare, riordinare i risultati
  con un secondo modello più accurato, detto *reranker*, e lasciare che sia
  l'agente a decidere quando cercare).
- {doc}`Il contesto è l'interfaccia </Agenti/context-engineering>`: la finestra
  di contesto vista da un agente, cioè quanto ne consumano gli strumenti e la
  cronologia, dove si conserva ciò che non vi entra più e quanto costa far
  ragionare il modello ad alta voce.
- {doc}`Architetture e valutazione </Agenti/architetture-e-valutazione>`: come
  si compongono più agenti in un sistema, e il problema aperto della loro
  valutazione, con cui si chiude il discorso su SWE-bench
  {cite}`jimenez2024swebench`. Il problema analogo, come valutare un modello
  che si limita a rispondere quando non esiste un'unica risposta giusta, trova
  posto più avanti, nella sezione su {doc}`LLMOps </MLOps/llmops>`.



`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello indovina come continua un testo. Un agente è il *sistema* che gli
  mette attorno delle mani e un metodo di lavoro, così che non si limiti a
  rispondere ma agisca: cerchi, esegua, prenoti, corregga il codice.
- Al centro c'è un ciclo che si ripete, osserva → ragiona → agisci → osserva,
  in cui il modello sceglie la mossa. Far «ragionare ad alta voce» il modello
  prima di agire (la catena di pensiero, in inglese *chain-of-thought*
  {cite}`wei2022chain`) aiuta, ma soprattutto nei conti e nei problemi di
  logica {cite}`sprague2025cot`.
- I quattro componenti sono il modello (il cervello), gli strumenti (le mani:
  cercare sul web, eseguire del codice, interrogare un servizio esterno), il
  ciclo di controllo (guarda, agisci, riguarda) e la memoria (ciò che il
  modello ha sott'occhio in quel momento, più un archivio esterno). Il modello
  scrive il bigliettino d'ordine, e il programma che gli sta attorno lo esegue.
- Gli agenti nascono adesso perché i modelli hanno imparato a capire una
  consegna scritta a parole: invece di programmare ogni caso, basta descrivere
  lo strumento e l'obiettivo e mostrare un caso già risolto. Il campo, però, è
  giovane {cite}`xi2023rise`, e lungo il ciclo i piccoli errori si accumulano:
  se ogni mossa riesce nove volte su dieci, indipendentemente dalle altre, si
  arriva in fondo a dieci mosse poco più di una volta su tre.
- I chatbot a regole della sezione su dialogo e chatbot (ELIZA, i sistemi a
  modulo) sono gli antenati rigidi degli agenti: funzionano benissimo nei casi
  previsti e non sanno che cosa fare negli altri. L'agente guadagna versatilità
  e perde prevedibilità.
- Per misurare un agente su un lavoro vero c'è SWE-bench
  {cite}`jimenez2024swebench`: segnalazioni di errore reali, e a giudicare le
  correzioni sono i test del progetto. Anche questa misura, però, va
  controllata.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un modello predice la continuazione di un testo. Un agente è il *sistema* che
  gli costruisce attorno strumenti e un ciclo di controllo, così che non si
  limiti a rispondere ma agisca: cerchi, esegua, prenoti, corregga il codice.
- Al centro c'è il ciclo osserva → ragiona → agisci → osserva, in cui l'LLM
  svolge il ruolo di *policy* e campiona l'azione dato il contesto,
  $a_t \sim \pi_\theta(\cdot \mid s_t)$. Il contesto è la storia delle
  osservazioni e delle azioni, non lo stato del mondo (un POMDP, in cui, finché
  la storia entra nella finestra, si decide sulla storia intera). Far
  «ragionare ad alta voce» il modello (chain-of-thought {cite}`wei2022chain`)
  aiuta, ma i guadagni misurati si concentrano su matematica e ragionamento
  simbolico {cite}`sprague2025cot`; in un agente la traccia scompone il
  compito, estrae dalle osservazioni ciò che serve e segue i progressi
  {cite}`yao2023react`.
- I quattro componenti sono il modello, gli strumenti (web, codice, API), il
  ciclo di controllo (percezione e azione) e la memoria (contesto più memoria
  esterna). Il modello *propone* le azioni; il runtime le *esegue*.
- Gli agenti diventano possibili adesso perché gli LLM addestrati a seguire
  istruzioni sanno eseguire una consegna in linguaggio naturale: l’*instruction
  tuning* e l’*in-context learning* rendono eseguibile «usa questo strumento».
  L'area, però, è giovane {cite}`xi2023rise`, e lungo il ciclo gli errori si
  accumulano.
- I chatbot a regole della {doc}`sezione su dialogo e chatbot
  </NaturalLanguageProcessing/dialogo-chatbot>` (ELIZA, i sistemi a frame) sono
  gli antenati rigidi degli agenti: l'agente basato su LLM generalizza la stessa
  idea con un motore linguistico flessibile, e guadagna versatilità perdendo
  prevedibilità.
- SWE-bench {cite}`jimenez2024swebench` misura un agente su compiti reali:
  2.294 segnalazioni di errore tratte da dodici progetti Python, ciascuna
  considerata risolta solo se la correzione supera tutti i test del progetto
  associati a quella segnalazione, che restano nascosti al sistema. Nel 2023
  il migliore dei modelli provati ne risolveva l’1,96%. Anche questa misura va
  verificata.
```

`````
