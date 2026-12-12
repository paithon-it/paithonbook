---
titolo_ricerca: "Ingegneria degli LLM: prompt, contesto e loop"
descrizione: "Come si programma un modello linguistico a parole: i tre livelli
  di prompt, contesto e ciclo, e perché si parla di ingegneria e non di magia."
---
# Prompt, contesto e loop: programmare gli LLM

```{image} ../figures/aperture/ingegneria-llm.png
:class: pt-apertura only-light
:width: 100%
:alt: Una mano posa una carta dentro una cornice vuota; accanto, altre carte messe da parte.
```

```{image} ../figures/aperture/ingegneria-llm-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una mano posa una carta dentro una cornice vuota; accanto, altre carte messe da parte.
```

Nel giugno 2025 Andrej Karpathy, tra i fondatori di OpenAI e per anni a capo
dell'intelligenza artificiale in Tesla, ha preso posizione a favore di un nome,
proposto da poco, per un lavoro che si faceva già. Su X, il social network che
fino al 2023 si chiamava Twitter, ha scritto di preferire «context engineering»
a «prompt engineering», e ha definito il primo come l'arte delicata, e insieme
la scienza, di riempire la finestra di contesto con *la giusta informazione per
il passo successivo* {cite}`karpathy2025context`.

In questo capitolo vediamo che cosa significa programmare un modello con le
parole. Partiamo da ciò che un LLM fa quando risponde e passiamo poi ai tre
livelli concentrici del lavoro: prompt, contesto e loop. Spieghiamo quindi
perché si parla di ingegneria e non di magia, e infine indichiamo le tre strade
da provare, in ordine di costo, quando il modello non risponde come vorremmo.

Chi arriva dal capitolo sugli agenti ha già incontrato il context engineering
nella {doc}`sezione sul contesto come interfaccia
</Agenti/context-engineering>`, e da lì ripartiamo. Il *prompt*, in senso
stretto, è il messaggio che si scrive al modello, cioè la richiesta vera e
propria; tutto il testo che il programma costruisce intorno alla richiesta è il
*contesto*. Nell'uso corrente, e nei nomi che compaiono nel codice, la parola
«prompt» indica spesso tutto il testo che arriva al modello. Qui invece i due
oggetti restano distinti, e fuori dal codice «prompt» ha sempre il senso
stretto.

Si pensi a un assistente che risponde ai clienti di un negozio. La frase «il
mio ordine non è arrivato» è il prompt, mentre il contesto è fatto delle
istruzioni di servizio che il programma mette sempre all'inizio del testo, dei
dati dell'ordine presi dall'archivio e dei messaggi scambiati in precedenza.
Gli esempi di richieste già risolte, che si mostrano al modello perché capisca
che cosa ci si aspetta, possono stare da una parte o dall'altra, a seconda di
chi li inserisce: fanno parte del prompt se li scrive chi fa la richiesta, del
contesto se li aggiunge il programma.

La finestra di contesto è la quantità massima di testo che un modello riesce a
leggere in una volta sola. La richiesta deve starci dentro insieme a tutto ciò
che vogliamo che il modello sappia prima di rispondere, e quando la finestra è
piena qualcosa va tolto per fare posto. Il limite è fisso, stabilito da chi ha
costruito il modello, e per questo riempire bene la finestra è un lavoro a sé.
Il «passo successivo» di cui parla Karpathy è la richiesta seguente, in un
lavoro che si svolge in più riprese. In altri termini, il context engineering
consiste nel *riempire bene una finestra*, e nel rifarlo a ogni passo.

Karpathy aveva preparato il terreno anni prima, quando aveva parlato di
**Software 2.0**, una numerazione che presuppone un Software 1.0, cioè il
software tradizionale, che una persona scrive riga per riga in un linguaggio di
programmazione. Nel Software 2.0, quello dei sistemi di apprendimento
automatico, nessuno scrive più il programma riga per riga: lo si *addestra*,
mostrandogli moltissimi esempi e lasciando che regoli a poco a poco i numeri
che contiene. Quei numeri sono i pesi della rete, milioni o miliardi, e
contengono tutto ciò che il modello ha imparato: sono il suo codice.

Nel 2025 Karpathy ha aggiunto un terzo stadio, il **Software 3.0**, osservando
che oggi, con i grandi modelli linguistici, «si programma in inglese»: il
prompt *è* il programma, scritto in lingua naturale invece che in Python. Con
«inglese» si intende qui la lingua naturale in generale, e negli esempi useremo
l'italiano. L'immagine è forte e va presa con prudenza, ma coglie un fatto vero,
da cui parte il prompt engineering: con questi modelli il comportamento del
sistema dipende dal testo che si scrive.

## Programmare a parole

Per programmare un modello linguistico bisogna sapere che cosa fa quando
risponde. Un LLM, cioè un grande modello linguistico (*large language model*),
è il componente che il capitolo sugli agenti ha messo al centro di ogni ciclo.
Compie una sola operazione, ripetuta moltissime volte: esamina il testo che ha
davanti e stima quale pezzo di testo verrà dopo.

```{figure} ../figures/cos-e-davvero-un-llm.svg
:name: fig-cos-e-un-llm
:alt: "La frase «Il gatto nero salta sul» entra nel modello, seguita da una casella vuota con un punto interrogativo. Il modello restituisce una graduatoria di parole con la loro probabilità: muro 41 per cento, tetto 20, ramo 11, divano 3, tavolo 2, e un 23 per cento distribuito su tutto il resto del vocabolario. Il modello non produce una risposta ma questa graduatoria: la risposta nasce dopo, pescandone un elemento."
:width: 92%

Che cosa restituisce un LLM: non una frase, ma una classifica di parole
possibili, ciascuna con la sua probabilità. Tutto ciò che sembra un dialogo è
questo passaggio, ripetuto.
```

La {numref}`fig-cos-e-un-llm` mostra il fatto su cui poggia tutto il resto:
dal modello esce una classifica di parole candidate, ciascuna con la sua
percentuale. Dopo «il gatto nero salta sul», ad esempio, il
modello potrebbe restituire muro 41%, tetto 20%, ramo 11%, e così via a
scendere fino alle ultime parole del vocabolario. La risposta si ottiene
estraendo a sorte una parola dalla classifica, con le percentuali come pesi:
«muro» esce circa quattro volte su dieci, «tetto» due. Questo modo di estrarre
si dice *campionare*, e spiega perché la stessa domanda può avere risposte
diverse. In statistica una classifica di questo tipo si chiama
«distribuzione».

Le voci della figura, propriamente, si chiamano *token*: sono i pezzi di parola
con cui il modello lavora, come abbiamo visto nella {doc}`sezione sui
tokenizzatori </NaturalLanguageProcessing/tokenizzatori>`. Diremo «parola»
dove la differenza non conta e «token» dove conta, cioè quando i token vanno
contati: in token si misura quanto testo entra nella finestra, e a token si
paga. A ogni passo il modello calcola, per ciascun token del vocabolario, la
probabilità che venga subito dopo il testo già scritto. In simboli, un modello
di parametri $\theta$ calcola $P_\theta(x_t \mid x_{<t})$, dove $x_t$ è un
token candidato e $x_{<t}$ sono i token che lo precedono. La risposta si
costruisce un token alla volta: il token estratto si aggiunge in coda al
testo, e il successivo si calcola sul testo così allungato.

Si noti che la classifica dipende dal testo che il modello ha davanti: se il
testo cambia, cambiano anche le percentuali. Per questo l'espressione
«programmare a parole» va presa alla lettera. Le parole che scriviamo al
modello sono la leva che sposta la classifica e, finché non interveniamo sul
modello stesso, sono l'unica che abbiamo.

Ne segue che con un LLM già addestrato, cioè con uno dei modelli che si trovano
pronti e sanno già leggere e scrivere, non si programma più modificando i pesi:
l'addestramento li ha fissati, e mentre si lavora sul testo restano congelati.
Il congelamento non è definitivo, perché i pesi si possono riaprire per
proseguire l'addestramento sui propri dati; questa operazione si chiama
fine-tuning ed è la strada più costosa, come mostra la
{numref}`fig-quale-leva`.

Di norma si lavora sul testo che mettiamo davanti al modello prima di
chiedergli una risposta. [Modificare quel testo
cambia il comportamento del sistema]{.pt-matita} quanto, nel software
tradizionale, lo cambia la riscrittura di una funzione.

`````{tab} Elementare

Un modello già addestrato è come un collega appena arrivato in ufficio. È
bravissimo e velocissimo e ha letto mezza biblioteca, ma non sa nulla del *tuo*
lavoro. Potresti mandarlo a un corso di formazione, però è una faccenda lunga e
costosa. Quello che puoi fare subito, ogni giorno e senza mandarlo da nessuna
parte, è spiegargli bene che cosa vuoi. Se gli dici soltanto «occupati dei
clienti» otterrai un certo risultato; se invece gli lasci un foglio con il
ruolo, tre esempi di risposte giuste e il tono da tenere, ne otterrai uno molto
migliore. Il collaboratore è lo stesso, con la stessa testa, e sono cambiate
soltanto le parole: programmare a parole è questo.

Fra le cose scritte sul foglio, l'aiuto più grande viene dai tre esempi già
svolti, eppure il collega non ha imparato niente, perché li ha soltanto letti.

Il foglio, però, non garantisce la stessa risposta due volte. Se glielo ridai
domani avrai qualcosa di simile, ma non la copia di oggi, come succede con
chiunque. E poiché parole diverse danno risultati diversi, a volte molto
diversi, sceglierle bene richiede metodo.

`````

`````{tab} Superiore

La tesi che un modello si programmi con le parole si inquadra nella
successione che Karpathy chiama Software 1.0 → 2.0 → 3.0. Nel Software 1.0 il
comportamento del sistema è codice imperativo scritto a mano. Nel Software 2.0
è un vettore di parametri $\theta$ appreso minimizzando una loss $\mathcal{L}$
su un insieme di dati: il programma è il risultato dell'ottimizzazione, e non
lo scrive il programmatore. Il Software 3.0 sposta di nuovo l'oggetto della
programmazione: $\theta$ resta *fisso*, cioè il modello pre-addestrato non si
modifica, e ciò che varia è il contesto $C$ passato in ingresso. Il sistema
genera

$$
\hat{y} \sim P_{\theta}(\,\cdot \mid C),
$$

dove $P_{\theta}$ è la distribuzione condizionata calcolata dal modello
congelato, $C$ è tutto il testo che gli forniamo (istruzioni, esempi,
documenti, cronologia) e $\hat{y}$ è la risposta, *campionata* da quella
distribuzione. I parametri di decoding (temperatura, top_p), descritti nella
{doc}`sezione sul prompt engineering <prompt-engineering>`, possono riscalare
e troncare la distribuzione prima del campionamento. Lo stesso $C$ può dare
risposte diverse a temperatura non nulla e, come mostra quella sezione,
perfino a temperatura zero. Programmare, dunque, significa progettare $C$.

Il meccanismo che rende possibile tutto questo è l’**in-context learning**,
documentato su larga scala da Brown e colleghi nel lavoro su GPT-3
{cite}`brown2020language`. Poche coppie richiesta → risposta inserite nel
contesto (il *few-shot*) bastano perché il modello esegua un compito nuovo
*senza alcun aggiornamento dei pesi*. Gli esempi, quindi, non addestrano il
modello: ne condizionano la risposta. La scoperta è raccontata nella
{doc}`sezione sui grandi modelli linguistici </Transformers/llm>`, mentre la
{doc}`sezione sul prompt engineering <prompt-engineering>` ne dà la
formulazione probabilistica.

`````

Si potrebbe concludere che tutto si riduca a scrivere una buona frase. È un
equivoco, ed è per evitarlo che dal prompt engineering si è passati a parlare
di context engineering. In un'applicazione reale fra noi e il modello c'è
sempre un programma: il sito, l'assistente, le righe di codice che raccolgono
la nostra richiesta e la inviano. È quel programma a scrivere il testo che
arriva al modello, e lo compone poco prima dell'invio mettendo insieme parti
con ruoli diversi: il risultato non è una frase sola.

Ogni invio è una *chiamata* al modello, e il carico che viaggia con la
chiamata prende in gergo il nome di **payload**. Il payload contiene anche le
impostazioni della chiamata, ad esempio la lunghezza massima della risposta, e
il contesto ne è la parte testuale. Il contesto va costruito, misurato e
ricostruito a ogni passo.

## Tre cerchi concentrici

La programmazione a parole si svolge su tre livelli, contenuti l'uno
nell'altro come cerchi concentrici ({numref}`fig-ingegneria-cerchi`), che
descriviamo dal più piccolo al più grande.

```{figure} ../figures/ingegneria-llm-cerchi.svg
:name: fig-ingegneria-cerchi
:alt: "Tre cerchi concentrici. Al centro, il più piccolo, porta la scritta \"prompt: il singolo messaggio\". Il cerchio mediano che lo racchiude porta la scritta \"contesto: la finestra come sistema\". Il cerchio esterno che racchiude entrambi porta la scritta \"loop: il processo iterativo\". A destra, una legenda ripete i tre nomi per esteso: prompt engineering, context engineering, loop engineering. In fondo, la riga che spiega il disegno: ogni cerchio contiene il precedente, il prompt nel contesto e il contesto nel loop."
:width: 70%

I tre livelli del «programmare a parole», l'uno dentro l'altro: il prompt (il
singolo messaggio) sta dentro il contesto (l'intera finestra come sistema),
che a sua volta sta dentro il loop (il processo che riempie di nuovo la
finestra a ogni passo).
```

Il primo cerchio, quello interno, è il **prompt engineering**, che lavora sul
singolo messaggio. Si occupa di come formulare un'istruzione perché il modello
faccia ciò che vogliamo: la chiarezza, gli esempi, il formato richiesto, il
modo di chiedere il ragionamento passo passo. È il livello a cui si pensa
d'istinto, e da lì si comincia.

Il secondo cerchio, che racchiude il primo, è il **context engineering**, che
tratta l'intera finestra come un sistema. Qui il prompt dell'utente è soltanto
una delle parti. Nella finestra ci sono anche le istruzioni di fondo, gli
esempi, la memoria di ciò che si è detto prima, i documenti recuperati da un
archivio e le descrizioni degli strumenti a disposizione, cioè delle operazioni
che il modello può chiedere al programma di eseguire per lui (cercare sul web,
interrogare un archivio, mandare una mail). Gli strumenti sono l'argomento
centrale del capitolo sugli agenti.

A questo livello il lavoro non consiste più nello scrivere una frase, ma nel
decidere che cosa mettere nella finestra, in quale ordine e con quale budget,
perché la finestra ha una dimensione finita e il testo si paga in proporzione
alla sua quantità. Chi chiama un modello da un programma riceve infatti una
fattura proporzionale al testo che gli invia e a quello che ne riceve. Nella
chat che si usa gratuitamente il costo è a carico di qualcun altro, ma esiste
lo stesso, e tutto il secondo cerchio ruota attorno a questo vincolo.

Il terzo cerchio, il più esterno, è il **loop engineering**, che riguarda il
processo intorno alle chiamate. Al suo interno c'è il ciclo dell'agente,
*osserva → ragiona → agisci*, che a ogni iterazione riempie di nuovo la
finestra e la ripulisce; intorno al ciclo c'è il programma che decide quando
farlo partire. È questo programma a stabilire quali informazioni portare da
un'iterazione all'altra, dove conservarle quando la finestra è piena, come
validare il risultato e quando fermarsi. Progettare questo processo è il
compito più difficile dei tre.

`````{tab} Elementare

Sei al ristorante e chiedi al sommelier, l'esperto di vini: «mi consigli un
vino per il pesce?». Quella domanda è il prompt. Il contesto è tutto ciò che il
sommelier ha davanti mentre risponde: il menù, la lista dei vini in cantina, la
cifra che gli hai detto di voler spendere, la bottiglia che ti è piaciuta la
volta scorsa. Il loop è la serata intera: lui propone, tu assaggi e storci il
naso, lui riparte dalla tua reazione, e così via fino alla bottiglia giusta.

Il tavolo, però, è piccolo come la finestra del modello, e dopo tre giri è
pieno di bicchieri. Il sommelier bravo sparecchia, ma prima annota sul taccuino
la riga che conta: «quel bianco no, troppo secco». Al quarto giro rilegge il
taccuino, non il tavolo. Un sommelier che si preoccupa soltanto di come è
formulata la domanda, e non sparecchia né annota niente, alla quarta bottiglia
ti riporta quel bianco: la domanda era perfetta, ma la serata è andata male.
La domanda sta dentro il tavolo apparecchiato, e il tavolo dentro la serata:
[ogni cerchio contiene quello precedente]{.pt-matita}.

`````

`````{tab} Superiore

L'annidamento dei tre livelli va inteso in senso letterale. Il prompt, cioè la
stringa d'istruzione, è una delle componenti del contesto $C$, la parte
testuale del payload composto prima della chiamata:
$C = [\,\text{system}, \text{esempi},
\text{memoria}, \text{documenti}, \text{strumenti}, \text{prompt}\,]$, dove
$\text{system}$ indica le istruzioni di fondo, quelle che fissano il ruolo. Il
contesto, a sua volta, è ciò che il loop produce e consuma a ogni iterazione.
Siano $C_t$ il contesto al passo $t$, $M_t$ la memoria esterna e $o_t$
l'osservazione di ritorno (l'output del modello su $C_t$, il risultato di uno
strumento); il ciclo è allora

$$
\left(C_{t+1},\; M_{t+1}\right) = g\!\left(C_t,\; M_t,\; o_t\right),
$$

dove $g$ è la politica che aggiorna la finestra e la memoria: aggiunge
l'osservazione utile, comprime o scarta la cronologia superflua, scrive nella
memoria esterna ciò che va conservato e ne riporta nella finestra ciò che serve
al passo successivo. Il loop engineering progetta $g$ e, insieme, il criterio
che stabilisce quando il compito è concluso.

Ottimizzare il singolo prompt senza occuparsi di $g$ significa curare un solo
istante del processo e trascurarne il resto, perché il prompt agisce in una
singola chiamata, mentre il loop dura quanto il compito. Per questo [i tre
livelli non sono alternativi ma annidati]{.pt-matita}, e conviene affrontarli
dal più piccolo al più grande.

`````

## Perché «ingegneria» e non «magia»

Il nome *engineering*, ingegneria, non serve a dare importanza all'attività.
Serve a prendere le distanze dal modo in cui la si trattava agli inizi, cioè
come una stregoneria: la ricerca della formula segreta, della parola che
«sblocca» il modello. Chiamarla ingegneria vuol dire ammettere tre cose poco
romantiche ma vere: ogni intervento possibile ha un costo, diverso dall'uno
all'altro; i risultati si misurano, invece di giudicarli a occhio; e di ogni
modifica si tiene traccia, come si fa con il codice.

Quando un modello non risponde come vorremmo, abbiamo davanti tre strade, di
costo crescente: riscrivere il messaggio; recuperare i documenti che mancano
al modello e fornirglieli insieme alla domanda (è il RAG, sigla di *retrieval
augmented generation*, «generazione con recupero»); oppure riaprire i pesi e
riaddestrare in parte il modello sui nostri esempi (è il fine-tuning). Le
prime due strade lasciano il modello intatto, mentre la terza lo modifica.

```{figure} ../figures/fine-tuning-rag-o-prompt.svg
:name: fig-quale-leva
:alt: "Schema a domande, un albero di decisione, che parte dal problema e passa subito dal prompt, indicato come la strada più economica e la prima da provare. Solo se il prompt non basta si scende alle due domande successive: se al modello mancano fatti o documenti propri la risposta è il RAG; se invece serve un comportamento costante che il prompt non riesce a tenere, è il fine-tuning; altrimenti si torna a riscrivere il prompt e a misurare."
:width: 88%

Tre strade in ordine di costo, che è anche l'ordine in cui si provano. La prima
domanda non è «quale tecnica è migliore» ma «il prompt ha già fallito?»; solo
dopo viene «cosa manca davvero».
```

L'ordine delle domande nella {numref}`fig-quale-leva` riflette già il modo di
ragionare di un ingegnere. [Si comincia dalla strada che costa meno e si sale
solo se serve]{.pt-matita}. Il fine-tuning, infatti, è più caro del prompt ma
non più avanzato: richiede esempi raccolti a mano e macchine su cui
addestrare, e va rifatto ogni volta che si cambia modello. Per questo va
giustificato da qualcosa che il prompt non poteva dare.

Quando il prompt non basta, per scegliere fra le altre due strade bisogna
chiedersi che cosa manchi davvero al modello. Se mancano dei *fatti* (un
manuale, l'archivio degli ordini, i nostri dati interni), la risposta è il
RAG. Se invece manca un *comportamento*, cioè un modo di rispondere che
nessuna istruzione riesce a mantenere costante su migliaia di richieste (il
gergo di un settore, il tono di un marchio, lo stile di un servizio clienti),
serve il fine-tuning. Entrambe le strade sono descritte per esteso nelle
sezioni sul {doc}`recupero e RAG </Transformers/rag>` e sul
{doc}`post-training </Transformers/post-training>`.

`````{tab} Elementare

Il foglio del collaboratore si riscrive ogni giorno, e il modo in cui lo si
riscrive fa la differenza fra un incantesimo e un mestiere. Un incantesimo si
pronuncia sperando che funzioni; un mestiere, invece, lavora dentro dei
vincoli. Sul foglio entra solo una certa quantità di testo, e ogni riga in più
è tempo che il collaboratore impiega a leggerla, cioè denaro.

Poi c'è la misura. Tieni da parte venti richieste prese fra quelle che
arrivano davvero; prima di adottare un foglio nuovo lo provi su quelle venti, e
sulle stesse venti riprovi anche il vecchio. Vince il foglio che sbaglia meno
e, a parità di errori, quello più corto. Con venti richieste diverse a ogni
prova i due fogli non si potrebbero confrontare, e con una richiesta sola la
prova non direbbe niente.

Infine le versioni: i fogli vecchi si datano e si conservano nel cassetto,
così, se il giovedì le risposte peggiorano, sai che il colpevole è il foglio di
mercoledì.

È una disciplina nata ieri: non ha leggi, ma regole pratiche che spesso danno
buoni risultati e qualche volta no, e chi ti promette la frase che funziona
sempre ti sta vendendo qualcosa.

`````

`````{tab} Superiore

Tre proprietà rendono l'attività ingegneristica e non magica. La prima è che i
vincoli sono reali e quantificabili: la finestra ammette un numero massimo di
token, e ogni token incide su latenza, memoria (la KV cache vista nel capitolo
sui Transformer) e denaro; del costo per token si occupa la {doc}`sezione su
capacità e costo </MLOps/capacita-e-costo>`. Non si ottimizza quindi «la
qualità» in astratto, ma la qualità *sotto vincolo di budget*. La seconda
proprietà è la misura: una versione del prompt o della politica di contesto si
valuta su una batteria di casi e, prima di sostituire la precedente, si
confronta con essa sugli stessi casi. La terza è il versionamento: *il prompt è
codice*, va messo sotto controllo di versione e trattato come un artefatto del
software, tema ripreso nel {doc}`capitolo su MLOps </MLOps/overview>`.

Si tratta di un'ingegneria giovane, fondata oggi più su euristiche che su
garanzie, con una terminologia ancora in assestamento: per un certo periodo
tutto si è chiamato «prompt engineering», finché non si è visto che il
problema da risolvere stava nel cerchio immediatamente più esterno, il
contesto.

`````

## Tre livelli intorno allo stesso modello

Il primo cerchio è l'argomento della {doc}`sezione sul prompt engineering
<prompt-engineering>`, che presenta le tecniche insieme alle prove che le
sostengono e ne mostra le fragilità; fra le tecniche c'è anche il
ragionamento passo passo richiesto esplicitamente, la *chain-of-thought*
{cite}`wei2022chain`. Il capitolo sugli agenti ha già trattato la parte del
secondo cerchio che riguarda un agente: quanto spazio occupano nella finestra
gli strumenti e la traccia dei suoi passi intermedi, e dove conservare ciò che
nella finestra non entra. La {doc}`sezione sul context engineering
<context-engineering>` tratta il secondo cerchio per intero, dalla composizione
del contesto entro un budget ai modi in cui si guasta.

Il terzo cerchio, il più esterno e il più difficile, è quello che distingue un
modello che risponde da un sistema che porta a termine un compito; lo tratta la
{doc}`sezione sul loop engineering <loop-engineering>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello già addestrato di norma non si modifica, perché riaprirlo è la
  strada più cara: si cambia invece il testo che gli si dà da leggere.
  Programmare a parole è questo, e Karpathy lo chiama «programmare in inglese»,
  intendendo la lingua umana in generale: in italiano funziona allo stesso
  modo.
- Nel foglio che gli si lascia contano soprattutto gli esempi: due o tre casi
  già risolti lo orientano verso il compito senza che impari niente di nuovo, e
  finita la risposta il modello è identico a prima.
- I cerchi sono tre, uno dentro l'altro: il singolo messaggio che scrivi (il
  prompt), tutto il testo che il modello ha davanti mentre risponde (il
  contesto), e la conversazione o il processo che ripete il giro più volte
  correggendo il tiro (il loop).
- Si parla di ingegneria e non di magia per tre ragioni concrete: c'è un limite
  (nella finestra entra solo una certa quantità di testo, e il testo si paga);
  si prova e si confronta, invece di giudicare a occhio; e si tiene traccia di
  che cosa si è cambiato, così, quando le risposte peggiorano, si sa perché.
- Quando il modello non risponde come vuoi, le strade si provano in ordine di
  costo: prima si riscrive il messaggio; se gli mancano dei fatti, si vanno a
  cercare i documenti che gli servono (il RAG); solo se manca un modo di
  rispondere che nessuna istruzione mantiene costante si riapre il modello (il
  fine-tuning).
- È un campo giovane, con più regole pratiche che leggi. Nessuna frase
  garantisce un risultato: le buone pratiche spostano le probabilità, ma non
  comandano la macchina, e chi promette certezze sta vendendo qualcosa.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Con un LLM istruito non si programma attraverso i pesi, congelati
  dall'addestramento, ma con le parole, cioè con il testo che gli si fornisce.
  Il congelamento non è definitivo: i pesi si possono riaprire per proseguire
  l'addestramento sui propri dati (è il fine-tuning), ma è la strada più cara
  da realizzare. Karpathy lo chiama Software 3.0 («si programma in inglese»),
  e nel 2025 ha sostenuto per questa pratica il nome context engineering
  {cite}`karpathy2025context`.
- Il meccanismo che lo rende possibile è l’in-context learning: pochi esempi
  inseriti nel contesto (*few-shot*) orientano il modello senza aggiornarne i
  pesi {cite}`brown2020language`. Gli esempi non addestrano il modello: ne
  condizionano la risposta.
- La programmazione a parole avviene su tre livelli concentrici: il prompt (il
  singolo messaggio) sta dentro il contesto (l'intera finestra come sistema),
  che a sua volta sta dentro il loop (il processo che riempie di nuovo la
  finestra a ogni passo).
- Si parla di ingegneria e non di magia per tre motivi: i vincoli sono reali
  (finestra finita, costo per token), i risultati si misurano e si
  confrontano, e il prompt si versiona, perché «il prompt è codice», come in
  MLOps.
- Le tre strade si provano in ordine di costo: il prompt per primo, il RAG se
  mancano fatti, il fine-tuning se manca un comportamento che nessuna
  istruzione mantiene costante. Il fine-tuning è la strada più cara, non la
  più avanzata.
- È una disciplina giovane, con più euristiche che garanzie e una terminologia
  ancora in assestamento. Non esistono formule magiche: si spostano le
  probabilità, ma non si comanda l'output.
- La {doc}`sezione sul contesto come interfaccia </Agenti/context-engineering>`,
  nel capitolo sugli agenti, spiega quanto costa lo spazio nella finestra di
  un agente e dove si conserva il materiale che non ci entra.
```

`````
