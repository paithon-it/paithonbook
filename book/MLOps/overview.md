---
titolo_ricerca: "MLOps: portare i modelli in produzione"
descrizione: "Che cos'è MLOps: perché il modello è solo la parte piccola del
  sistema, il ciclo di vita di un modello e perché non basta un notebook."
---
# MLOps: mettere i modelli in produzione

```{image} ../figures/aperture/mlops.png
:class: pt-apertura only-light
:width: 100%
:alt: Una scatolina nera al centro, circondata da scatole molto più grandi collegate da tubi.
```

```{image} ../figures/aperture/mlops-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una scatolina nera al centro, circondata da scatole molto più grandi collegate da tubi.
```

C'è una figura, in un articolo del 2015, che da sola vale un capitolo intero.
La disegnano alcuni ingegneri di Google, D. Sculley e i suoi colleghi, per una
conferenza di apprendimento automatico {cite}`sculley2015hidden`. Al centro del
foglio c'è un rettangolino nero, minuscolo, con dentro due parole: *codice ML*.
Rappresenta l'unica parte di cui di solito si occupano i libri, i corsi e gli
articoli scientifici: il modello, l'algoritmo, la rete che impara. Tutto
intorno, da ogni lato, ci sono scatole molto più grandi, ciascuna per un lavoro
diverso: raccogliere i dati e controllarli, ricavarne le feature,
tenere in ordine le impostazioni, far funzionare il programma che riceve le
richieste e restituisce le risposte (in gergo il *serving*), sorvegliare il
funzionamento dell'insieme e analizzarlo, amministrare i computer che eseguono
i calcoli. Il messaggio della figura è che addestrare il modello è soltanto una
piccola parte del lavoro: il resto è il sistema che gli sta intorno.

Si sente ripetere spesso che moltissimi modelli non arrivano mai **in
produzione**, cioè a essere usati ogni giorno da persone reali. È
un'osservazione diffusa, ma più aneddotica che misurata. Il problema che sta
alla base, però, è documentato. Una rassegna di casi reali lo ricostruisce fase
per fase, e mostra quanti ostacoli si incontrino in *ogni* tappa del percorso
che porta un modello dal prototipo al servizio: nella raccolta e nella verifica
dei dati, nella consegna del modello al mondo reale (il *deployment*), nella
sua sorveglianza e nella sua manutenzione {cite}`paleyes2022challenges`. In
altre parole, in laboratorio i modelli fanno previsioni accurate, ma nessuno ha
pensato a come fornire loro i dati in produzione, a come aggiornarli e a come
tenerli sotto controllo. Tutto ciò che sta intorno al modello ha ormai un nome,
**MLOps**: la sigla unisce *ML*, per machine learning, e *Ops*, per operazioni,
cioè la gestione quotidiana di ciò che è in funzione.

In questo capitolo seguiamo il modello fuori dal laboratorio. Vediamo anzitutto
perché l'addestramento è soltanto una piccola parte del sistema, che cosa si
intende per MLOps e perché il ciclo di vita di un modello ha la forma di un
anello e non di una linea. Chiariamo poi che cosa manca al notebook, e infine
presentiamo le sezioni che affrontano, una per una, le tappe dell'anello.

## Il modello è la parte piccola del sistema

Chi comincia vede soltanto il rettangolino della figura di Sculley, ed è un
errore di prospettiva comprensibile: nei primi passi, «fare machine learning»
vuol dire scegliere un modello, addestrarlo e misurarne l'accuratezza. Queste
operazioni si svolgono in un **notebook**, un documento interattivo
composto di brevi porzioni di programma, le *celle*, che si eseguono una alla
volta e mostrano ciascuna il suo risultato subito sotto.

Il notebook è comodo per sperimentare, e di solito il modello nasce lì. Finché
si resta sul proprio computer, il lavoro sembra finito quando la metrica sui
dati di prova è buona. Eppure un modello serve soltanto se qualcuno lo usa, e
[la distanza fra «funziona nel mio notebook» e «funziona per migliaia di
persone, ogni giorno, per anni» sta quasi tutta fuori dal modello]{.pt-matita}.

`````{tab} Elementare

Un cuoco inventa un piatto memorabile. Ha risolto il problema più difficile, ma
non ha ancora aperto il ristorante: per servire quel piatto a cento clienti ogni
sera ci vogliono una cucina attrezzata, un magazzino in cui le forniture non
finiscono mai, i camerieri, un sistema per prendere le comande, l'igiene a norma
e i conti in ordine.

Il modello addestrato è il piatto, e la sua ricetta funziona. MLOps è tutto il
resto del ristorante, ed è da lì che vengono quasi sempre i guai: dal magazzino
che si svuota, dal fornitore che cambia gli ingredienti, dalla cucina da pulire
ogni giorno, più che dalla ricetta.

Ad esempio, per aprire con un mese di anticipo hai comprato un congelatore di
seconda mano. Il giorno in cui lo installi quella scelta non ti costa niente:
ti costa ogni sera d'estate in cui il congelatore si ferma e il piatto migliore
del mondo resta in cucina. Le scorciatoie prese per fretta si pagano così, a
rate e per anni.

Questa cucina, però, ha una complicazione che una cucina vera non ha. Le sue
ricette formano un unico equilibrio: le dosi di tutti i piatti sono state tarate
insieme, sugli ingredienti che c'erano, invece di essere scritte una per piatto.
Se il fornitore cambia i pomodori e le ricette si ritarano sui pomodori nuovi
(per il modello, vuol dire riaddestrarlo), si ritarano tutte, e le dosi possono
cambiare anche nei piatti che non contengono affatto pomodoro.

Anche se non si ritara niente, il pomodoro nuovo cambia ogni piatto in cui
entra, e di quanto lo cambi dipende da tutti gli altri ingredienti del piatto,
che si mescolano con lui. Per questo una cucina del genere va tenuta sotto
controllo, invece di darla per finita.

`````

`````{tab} Superiore

Sculley e colleghi descrivono il fenomeno con il concetto di **debito tecnico**
(*technical debt*) {cite}`sculley2015hidden`. Nel software tradizionale le
scorciatoie adottate per fretta costituiscono un debito, che si ripaga più
avanti con gli interessi. Un sistema di apprendimento automatico accumula, oltre
a questo, un debito *aggiuntivo* e più insidioso, perché la sua complessità si
nasconde nei dati e non soltanto nel codice. Il sistema in produzione comprende
le pipeline di raccolta e validazione dei dati, l'estrazione e la trasformazione
delle *feature*, un livello di *serving* che espone il modello, il monitoraggio
e la gestione della configurazione e delle risorse; il codice di addestramento
ne costituisce una frazione minima.

Il debito più caratteristico è l’**entanglement** (letteralmente, l'intreccio),
riassunto dal principio **CACE**: *Changing Anything Changes Everything*. In un
modello di ML quasi nessuna *feature* agisce indipendentemente dalle altre.
Consideriamo modifiche come cambiare la distribuzione di un solo ingresso,
aggiungerne o toglierne uno, ritoccare un iperparametro. Al riaddestramento
successivo ciascuna di esse può alterare il peso di tutte le feature, anche di
quelle che non ha toccato, perché i pesi si stimano congiuntamente: una feature
che cambia ridistribuisce il contributo di quelle correlate con essa, come
accade ai coefficienti di una regressione con predittori correlati.

Se il modello non viene riaddestrato, cambia soltanto l'ingresso; l'effetto
sull'uscita dipende però ancora dai valori di tutte le altre feature, tranne
che nei modelli additivi, nei quali ogni feature contribuisce indipendentemente
dalle altre. In entrambi i casi, esclusi i modelli additivi non riaddestrati,
le predizioni si spostano in modo non locale e difficile da prevedere. È
l'opposto della modularità a cui ci ha abituati l'ingegneria del software
tradizionale, e per questo un sistema di ML non si governa con le sole pratiche
del software classico.

`````

## Che cos'è MLOps

Il nome MLOps ricalca quello di **DevOps**. Un tempo chi lavorava al software si
divideva in due gruppi separati: chi scriveva i programmi (*Dev*, lo sviluppo) e
chi li teneva in funzione (*Ops*, le operazioni). DevOps è il modo di lavorare
con cui i due gruppi hanno smesso di essere separati, e si fonda su un
principio: tutto ciò che sta fra lo sviluppo e le operazioni deve diventare
automatico e tracciato.

In concreto, si conserva ogni versione del programma, e non soltanto l'ultima. A
ogni modifica, senza che nessuno debba chiederlo, un computer dedicato riprende
il programma, lo sottopone a tutte le prove e, se le supera, lo pubblica al
posto della versione precedente. Questo meccanismo si chiama **CI/CD**, dalle
iniziali di *continuous integration* e *continuous delivery* (o *deployment*),
integrazione e distribuzione continue: il controllo e la pubblicazione avvengono
di continuo, invece che una volta ogni tanto. Infine, si sorveglia il programma
in funzione. Il risultato è che pubblicare una versione nuova diventa
un'operazione ordinaria, e non più un evento straordinario.

MLOps applica la stessa cultura al ciclo di vita del machine learning
{cite}`kreuzberger2023machine`, con una complicazione in più, che è il cuore
della disciplina. Si chiamano **artefatti** i pezzi che compongono il lavoro
finito e che si conservano versione per versione. Nel software classico
l'artefatto è uno solo, il codice; nel machine learning gli artefatti sono tre:
il codice, i dati e il modello addestrato. [Due dei tre non sono
testo]{.pt-matita}.

La differenza conta perché gli strumenti con cui da decenni si conserva la
cronologia del software sono pensati per il testo: sanno dire quale riga di un
programma è cambiata fra ieri e oggi. Su una cartella di immagini quel
confronto non ha senso, e lo stesso vale per il file che contiene i pesi del
modello, cioè i milioni di numeri che l'addestramento ha aggiustato e in cui
consiste ciò che il modello ha imparato. In entrambi i casi si tratta di file
enormi, che al loro interno non hanno righe da confrontare.

`````{tab} Elementare

C'è una differenza tra saper cucinare e saper mandare avanti una catena di
ristoranti. Il cuoco tiene la ricetta a mente e aggiusta le dosi a occhio, e
ogni suo piatto è un po’ diverso dal precedente: per lui è un pregio. Una catena
che serve mille coperti al giorno in venti città non può permetterselo: la
ricetta va scritta al grammo, gli ingredienti devono essere sempre gli stessi, e
il piatto di oggi a Milano deve essere identico a quello di ieri a Napoli. Serve
la **riproducibilità**: chiunque segua la procedura deve ottenere lo stesso
risultato.

Perché un piatto si possa rifare, si conserva tutto: la ricetta scritta, le
cassette di pomodori di quella mattina, con la data e il nome del fornitore, e
il lotto di salsa che se n'è ricavato, in barattoli numerati. Se fra sei mesi un
cliente si lamenta, il numero sul barattolo dice da quale ricetta, da quali
forniture e da quale mattina viene quel piatto; senza quel numero, il piatto è
buono o cattivo e non si sa perché. Inoltre nessun capocuoco rifà la salsa a
mano ogni volta: la preparazione è automatica e segue sempre lo stesso ordine.

MLOps è il passaggio dal cuoco geniale alla catena affidabile. Non toglie nulla
alla bravura di chi inventa il modello: le aggiunge la disciplina che permette
di rifarlo identico, di aggiornarlo senza guastare niente e di accorgersi in
tempo quando qualcosa va storto.

`````

`````{tab} Superiore

Kreuzberger e colleghi definiscono MLOps come una pratica d'ingegneria che
unisce il machine learning, l'ingegneria del software (in particolare DevOps) e
l'ingegneria dei dati, e ne elencano i principi: automazione CI/CD,
orchestrazione dei flussi di lavoro, riproducibilità, versionamento di dati,
modello e codice, collaborazione, addestramento e valutazione continui,
tracciamento dei metadati, monitoraggio continuo e anelli di retroazione
{cite}`kreuzberger2023machine`.

Il nucleo operativo è la terna versionata di dati, codice e modello. Rendere
riproducibile un esperimento significa poter ricostruire una predizione a
partire da tre elementi: (a) la versione esatta del dataset di addestramento,
(b) la versione del codice e degli iperparametri, (c) i pesi del modello che ne
sono risultati.
Ne derivano le pratiche fondamentali: il *data versioning* e il *feature store*
per gli ingressi, l’*experiment tracking* per associare le metriche alle
configurazioni, il *model registry* per i modelli e le pipeline automatizzate
che rieseguono con un solo comando l'intero percorso, dal dato grezzo al modello
servito.

Gli obiettivi sono l'automazione e la tracciabilità: ridurre il lavoro che si
ripete a mano ogni volta, rendere ripetibile ogni rilascio e riconducibile ogni
predizione agli artefatti che l'hanno prodotta. È la tesi di fondo dei testi che
hanno sistematizzato la disciplina, a cominciare da *Designing Machine Learning
Systems*, che già nel sottotitolo definisce la costruzione di un sistema di ML
un processo iterativo (*an iterative process*). Il rilascio di un modello,
infatti, non conclude il lavoro: le sue prestazioni degradano nel tempo, e il
modello va sorvegliato e aggiornato di continuo {cite}`huyen2022designing`.

`````

## Il ciclo di vita di un modello

Rispetto al software che si consegna una volta sola, la differenza più
importante è questa: [un modello in produzione è un processo da tenere in vita
più che un risultato da archiviare]{.pt-matita}. Siamo abituati a pensare al
machine learning come a una linea retta: si raccolgono i dati, si addestra il
modello, lo si valuta, lo si consegna, e il lavoro è finito. La consegna, però,
è il punto in cui il modello incontra il mondo reale, e il mondo reale cambia.

Per questo un modello in produzione va sorvegliato: prima o poi i dati che
incontra smettono di somigliare a quelli su cui è stato addestrato. Questo
spostamento, che può essere lento o improvviso {cite}`gama2014survey`, si chiama
deriva (in inglese *drift*). È il fenomeno descritto in {doc}`Quando i dati
cambiano </MachineLearning/dati-che-cambiano>`, dove lo si misura con gli
strumenti della statistica; in produzione lo deve affrontare chi tiene acceso il
servizio. Quando la deriva si presenta si torna all'inizio: si raccolgono
nuovi dati e si addestra di nuovo il modello. Il percorso si chiude quindi in un
**anello** ({numref}`fig-mlops-ciclo-vita`).

```{figure} ../figures/mlops-ciclo-vita.svg
:name: fig-mlops-ciclo-vita
:alt: Cinque nodi disposti in cerchio e collegati da frecce in senso orario (Dati, Addestramento, Valutazione, Deploy, Monitoraggio) formano un anello chiuso; una freccia terracotta tratteggiata chiude il ciclo riportando dal Monitoraggio ai Dati con l'etichetta drift.
:width: 80%

Il ciclo di vita di un modello come anello chiuso. Il monitoraggio in
produzione non è un capolinea: quando rileva il *drift* rimanda ai dati, e il
ciclo ricomincia.
```

`````{tab} Elementare

Un quadro, una volta appeso al muro, non ha più bisogno di niente. Un modello
somiglia piuttosto a un giardino: lo pianti (i dati), lo fai crescere
(l'addestramento), controlli che sia sano (la valutazione), lo apri al pubblico
(il deploy), e poi ci torni ogni giorno ad annaffiare e a guardare se una
pianta si ammala (il monitoraggio). Le stagioni cambiano e il terreno si
impoverisce, quindi il giardino peggiora anche in un anno in cui non hai
toccato niente: ciò che andava bene a maggio non basta più a novembre. Per un
giardiniere ripiantare è ordinaria amministrazione, e nessuno lo considera una
sconfitta.

Piantare, far crescere, controllare e aprire al pubblico sono azioni che conosci
già. La novità è tornare a guardare: quando chi sorveglia il modello in
produzione si accorge che i dati sono cambiati, la freccia dell'anello riporta
all'inizio.

Non tutte le frecce, però, riportano al primo passo: ciascuna torna al punto in
cui è nato il difetto. Se il basilico cresce ma non profuma (il modello supera
la prova e poi risponde male), potare, cioè riaddestrare sugli stessi dati, non
serve: la causa sta più a monte, nel terreno e nella scelta dei semi (i dati e
le informazioni che si danno al modello). Se invece i sacchetti dei semi avevano
le etichette scambiate (esempi in cui la risposta indicata come giusta è
sbagliata), il raccolto è rigoglioso ma inservibile, e si ricomincia dai
sacchetti.

`````

`````{tab} Superiore

Uno studio condotto in Microsoft ha formalizzato in nove fasi il flusso di
lavoro del ML {cite}`amershi2019software`: definizione dei requisiti del
modello, raccolta dei dati, pulizia dei dati, etichettatura, *feature
engineering*, addestramento, valutazione, deployment e monitoraggio. Più
dell'elenco conta la sua topologia: le fasi non formano una catena lineare, ma
un grafo con numerosi cicli di ritorno. Il monitoraggio retroagisce sulla
raccolta dei dati (è la freccia del *drift*); una valutazione insoddisfacente
rimanda al *feature engineering* o alla raccolta; un errore nell'etichettatura
obbliga a rivedere i dati a monte.

Rispetto a DevOps, il ML presenta due retroazioni specifiche, assenti nel
software tradizionale. La prima è la dipendenza dai dati, che cambiano nel tempo
e degradano il modello senza che sia stata toccata una sola riga di codice; la
seconda è la necessità di riaddestrare come operazione ordinaria, e non come
eccezione. È questa la ragione strutturale per cui il ciclo è un anello e non un
segmento.

`````

## Perché non basta il notebook

Il notebook è il luogo in cui il modello nasce, ma di solito lo si scambia anche
per il luogo in cui il lavoro finisce. In realtà è soltanto la prima delle
cinque caselle ({numref}`fig-cinque-tappe`): dopo il notebook il modello deve
uscire dal foglio di lavoro, diventare raggiungibile da altri programmi, portare
con sé su altri computer lo stesso ambiente in cui è nato e poi restare sotto
controllo per anni.

```{figure} ../figures/dal-notebook-alla-produzione.svg
:name: fig-cinque-tappe
:alt: "Cinque tappe in fila dal notebook alla produzione: l'esperimento nel notebook, l'estrazione in programmi di cui si conserva ogni versione, il rilascio dietro uno sportello a cui altri programmi possono rivolgersi, il confezionamento in una scatola che porta con sé lo stesso ambiente su ogni computer e infine la sorveglianza continua. Una freccia tratteggiata torna dall'ultima tappa alla prima. Solo la prima è quella che di solito si considera «il lavoro»."
:width: 100%

Il notebook è la prima delle cinque caselle, non l'ultima. Dopo di lui il
codice esce dal foglio e diventa un programma di cui si conserva ogni versione
(`Git`); il programma viene messo dietro uno sportello a cui altri programmi
possono rivolgersi (l’*API*); lo sportello viene chiuso in una scatola che
porta con sé, su ogni computer, lo stesso ambiente (l’*immagine* da cui si
avvia un *container*); e solo allora il servizio si apre al pubblico, sotto
sorveglianza. Le quattro tappe che seguono la prima non aggiungono intelligenza
al modello, ma creano le condizioni perché quell'intelligenza serva a qualcuno.
La freccia che in fondo torna indietro è l'anello, e da lì si ricomincia.
```

[Quattro caselle su cinque vengono *dopo* il notebook]{.pt-matita}. La
costruzione del modello occupa per intero la prima: la teoria e gli strumenti
con cui si addestra una rete, come quelli di {doc}`PyTorch </PyTorch/overview>`,
sono le conoscenze da cui si parte.

Si capisce perché un notebook non basta elencando ciò che non fa. Non mette il
modello a disposizione di chi deve usarlo, e non decide nemmeno *come* farlo:
un caso per volta, mentre l'utente aspetta, oppure tutti insieme
durante la notte, a gruppi (ciascun gruppo, in gergo, è un *batch*). Non sa dire
se i dati di oggi somigliano ancora a quelli di ieri. Non registra quale
versione dei dati ha prodotto quali pesi, cioè l'informazione che fra sei mesi
servirebbe per capire *perché* una predizione è quella. Infine, non riaddestra
il modello da solo quando il mondo cambia.

## L'anello, un nodo alla volta

Le sezioni del capitolo percorrono l'anello un nodo alla volta.

- {doc}`Dal notebook alla produzione </MLOps/dal-notebook-alla-produzione>`
  descrive che cosa cambia quando si esce dall'ambiente di sperimentazione: la
  riproducibilità, il versionamento degli artefatti (dati, codice, modello), la
  tracciabilità degli esperimenti e il debito tecnico da tenere sotto controllo.
- {doc}`Dati e pipeline </MLOps/dati-e-pipeline>` tratta la parte più grande e
  più trascurata del sistema. La pipeline dei dati è la sequenza di passaggi che
  prende il dato grezzo, lo pulisce e lo consegna al modello pronto per l'uso.
  La sezione spiega come si raccolgono i dati, come si controllano e come si
  garantisce che i dati su cui il modello impara e quelli su cui risponde siano
  costruiti allo stesso modo.
- {doc}`Servire un modello </MLOps/deployment-e-serving>` spiega come si mette
  il modello *in ascolto*: se rispondere a una richiesta per volta oppure a
  mille richieste insieme, di notte; quanto si aspetta una risposta (la
  *latenza*) e quante risposte si servono al secondo (il *throughput*); come si
  sostituisce un modello con uno nuovo, facendolo provare prima a pochi utenti
  per non guastare niente.
- {doc}`Monitoraggio e drift </MLOps/monitoring-e-drift>` riguarda la
  sorveglianza in produzione: come si controlla che cosa entra nel modello, che
  cosa ne esce e quanto sbaglia, come ci si accorge della deriva e come si
  decide *quando* intervenire di nuovo sul modello.
- {doc}`LLMOps </MLOps/llmops>` mostra che cosa cambia con i grandi modelli
  linguistici (in sigla LLM, *large language model*): sono modelli che di
  solito si prendono già addestrati e si *interrogano*, producono testi da
  giudicare senza che esista una sola risposta giusta, e hanno un costo che si
  misura in pezzi di testo, i *token*.
- {doc}`Misurare un servizio </MLOps/metriche-di-servizio>` chiarisce che cosa
  si intende per «veloce» quando la risposta non arriva tutta insieme ma una
  parola alla volta: quanto si aspetta la prima parola, con quale ritmo
  arrivano le successive, e perché le medie ingannano.
- {doc}`Capacità e costo </MLOps/capacita-e-costo>` affronta la scelta di
  quante copie del modello tenere accese mentre il traffico sale e scende: come
  si misura il carico che una copia sopporta, quali segnali osservare per
  decidere di accenderne altre, quanto tempo impiega una copia nuova ad avviarsi
  e quanto costa ogni token servito.
- {doc}`Davanti ai modelli </MLOps/gateway-e-affidabilita>` presenta il punto
  di accesso unico, il *gateway*, da cui passano tutte le chiamate: chi può
  passare e quanto può chiedere, come reagire senza peggiorare la situazione
  quando un modello non risponde, a quale modello inviare ciascuna richiesta, e
  come si verifica, guastando il sistema di proposito, che tutto questo regga.
- {doc}`Servire un agente </MLOps/servire-un-agente>` considera il caso in cui
  le richieste arrivano da un agente: le chiamate dipendono l'una dall'altra e
  si fermano ad aspettare il risultato di uno strumento, e bisogna decidere che
  cosa fare della memoria nel frattempo, a quali chiamate dare la precedenza e a
  quale copia del modello inviarle.
- {doc}`Il conto in energia </MLOps/energia-e-impronta>` esamina l'unica voce
  del conto che non si dichiara quasi mai: dove si consuma l'energia (quando si
  genera una parola alla volta, più negli spostamenti dei dati che nei
  calcoli), come si passa dall'energia ai grammi di anidride carbonica, e
  perché, in un modello che resta in servizio per anni e risponde a molte
  richieste, rispondere costa più che addestrare.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Addestrare un modello è la parte piccola del lavoro: è il piatto del cuoco,
  mentre il ristorante è tutto il resto (le forniture, la cucina, il servizio in
  sala). Nella figura del 2015 di Sculley e colleghi, la parte di cui parlano i
  libri è un rettangolino circondato da scatole più grandi.
- Un modello è in produzione quando ha smesso di essere un esperimento e lo
  usano persone reali, ogni giorno. La distanza fra le due situazioni sta quasi
  tutta fuori dal modello.
- Le cose da conservare sono tre, e non una: il programma, i dati e il modello
  addestrato. Nel software normale basta il primo, e per questo i suoi
  strumenti qui non bastano.
- Nessuna parte è separata dalle altre: quando si ritarano le ricette su un
  ingrediente cambiato, possono cambiare le dosi di tutti i piatti, anche dove
  non te lo aspetti. Per questo un sistema del genere va sorvegliato, invece di
  darlo per finito.
- Il percorso è un anello, e non una linea con un traguardo: dati,
  addestramento, valutazione, apertura al pubblico, sorveglianza, e da lì di
  nuovo i dati. Un modello somiglia a un giardino da curare più che a un quadro
  appeso.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L'addestramento è una frazione piccola del sistema: nella figura di Sculley e
  colleghi il «codice ML» è un rettangolo minuscolo circondato da dati,
  feature, serving, monitoraggio e configurazione {cite}`sculley2015hidden`.
  Portare un modello dal prototipo al servizio reale è un problema d'ingegneria
  a sé, con ostacoli a ogni tappa {cite}`paleyes2022challenges`.
- MLOps estende la cultura DevOps (automazione, CI/CD, monitoraggio) al ciclo
  di vita del ML, e aggiunge i dati e il modello agli artefatti da versionare,
  accanto al codice {cite}`kreuzberger2023machine`.
- Il debito tecnico del ML è aggravato dall’entanglement (principio CACE:
  *Changing Anything Changes Everything*): quasi nessuna feature agisce
  indipendentemente dalle altre. Al riaddestramento i loro pesi si stimano
  congiuntamente, e anche a modello fermo, salvo nei modelli additivi,
  l'effetto di ciascuna dipende dalle altre.
- Il ciclo di vita è un anello, non una linea: dati → addestramento →
  valutazione → deploy → monitoraggio → (drift) → di nuovo dati. Lo studio di
  Microsoft lo descrive in nove fasi con molte retroazioni
  {cite}`amershi2019software`.
- Un notebook non basta, perché gli mancano il serving, il monitoraggio, la
  tracciabilità e il riaddestramento. Un modello in produzione è un processo da
  tenere in vita, non un risultato da archiviare {cite}`huyen2022designing`.
```
`````
