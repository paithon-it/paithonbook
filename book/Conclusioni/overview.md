---
titolo_ricerca: "Conclusioni: il cammino fatto e come continuare a imparare"
descrizione: "Il cammino del libro visto dall'alto, i fili che lo tengono
  insieme, dove sta andando l'AI, i limiti di quello che sappiamo e come
  continuare a imparare."
---
# Conclusioni

```{image} ../figures/aperture/conclusioni.png
:class: pt-apertura only-light
:width: 100%
:alt: Un piccolo palcoscenico con il sipario tutto aperto: in scena, un meccanismo di ingranaggi.
```

```{image} ../figures/aperture/conclusioni-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un piccolo palcoscenico con il sipario tutto aperto: in scena, un meccanismo di ingranaggi.
```

Siamo partiti, nell'introduzione, da una frase di Joseph Weizenbaum: «si dice
che spiegare sia dissolvere l'incanto» {cite}`weizenbaum1966eliza`. Weizenbaum
intendeva che un trucco, quando si capisce come è fatto, smette di sembrare
magia. Adesso possiamo dire com'è andata. In {{ n_capitoli_meno_uno_lettere }}
capitoli siamo passati dall'algebra lineare alle reti che generano immagini,
dagli alberi di decisione agli agenti che usano strumenti, dal codice che fa
lavorare una scheda grafica alle domande su chi risponde quando un modello
sbaglia. [Nei meccanismi incontrati non è rimasto quasi niente di
prodigioso]{.pt-matita}: guardati da vicino, sono calcoli.

All'inizio mancavano gli strumenti per capire come funzionano queste macchine e
per distinguere ciò che sanno fare da ciò che sembrano fare; adesso li abbiamo.
Sono una [valutazione](../MachineLearning/overfitting-validazione.md) condotta
su esempi che il modello non ha mai visto e alcuni modi di [guardargli
dentro](../Interpretabilita/overview.md). Dalla fine del percorso si vede anche
un disegno d'insieme che i singoli capitoli, letti uno alla volta, non
lasciavano intravedere.

## Il percorso, guardato dall'alto

Se lo si ripercorre seguendo le domande, e non l'ordine dei capitoli, il
cammino comincia dalle basi matematiche: vettori, matrici, derivate,
probabilità. Non erano un rito d'iniziazione, ma il vocabolario con cui si è
scritto tutto il resto. Un neurone, ad esempio, calcola il prodotto scalare fra
ingressi e pesi, lo stesso calcolo con cui si fa il totale di uno scontrino,
moltiplicando ogni prezzo per la sua quantità e sommando i risultati. Al
prodotto aggiunge un termine fisso,
il bias, e applica al totale una funzione non lineare:
$g(\mathbf{w}^\top\mathbf{x}+b)$. L'apprendimento, a sua volta, è una discesa
del gradiente: a ogni passo i parametri si spostano nella direzione opposta al
gradiente della perdita, che è la direzione in cui l'errore diminuisce più
rapidamente. Un modello probabilistico, infine, risponde con una distribuzione
invece che con un solo valore, cioè con un elenco di risposte possibili,
ciascuna accompagnata dalla probabilità che il modello le assegna.

Il machine learning classico ha poi insegnato la disciplina su cui poggia tutto
il resto. I dati su cui il modello impara vanno tenuti separati da quelli su
cui lo si misura, e bisogna sorvegliare l’**overfitting**, cioè il modello che
impara a memoria gli esempi visti e poi sbaglia davanti a quelli nuovi: solo
così la misura è onesta. Questa separazione vale allo stesso modo
per un modello con dieci parametri (i valori che l'addestramento regola) e per
uno con mille miliardi. Cambia invece il modo in cui l'overfitting si presenta:
nei modelli molto grandi la curva a U dell'errore lascia il posto alla
{ref}`doppia discesa <sec-doppia-discesa>`. La [teoria
dell'apprendimento](../TeoriaApprendimento/garanzie-e-reti.md) si chiude su una
domanda che non ha ancora una risposta completa: perché un modello capace di
imparare a memoria qualunque cosa funzioni bene lo stesso su esempi nuovi.

Le reti neurali hanno cambiato la scala, e ci hanno costretti a occuparci anche
dell’implementazione. Con [PyTorch](../PyTorch/addestramento.md) abbiamo
impilato strati e scritto a mano il ciclo di addestramento (il *training
loop*); studiando la [GPU](../GPU/gerarchia-memoria.md) abbiamo visto perché
una moltiplicazione di matrici è veloce solo se i numeri arrivano dalla memoria
abbastanza rapidamente da tenere occupato il processore. Le [reti
convoluzionali](../DeepLearning/reti-convoluzionali.md) hanno insegnato alle
macchine a vedere. Il punto di svolta è
[AlexNet](../DeepLearning/architetture-storiche.md), che nel 2012 vince la gara
di riconoscimento di immagini ImageNet con un errore, misurato sulle prime
cinque risposte, più basso di quasi undici punti percentuali rispetto al
miglior metodo costruito a mano, cioè basato su caratteristiche scelte da un
esperto invece che apprese.

[Le reti che leggono un testo una parola dopo
l'altra](../NaturalLanguageProcessing/modelli-sequenza.md), e dopo di loro i
[Transformer](../Transformers/attenzione.md), che per interpretare una parola
la confrontano con tutte le altre, hanno insegnato alle macchine a leggere e a
scrivere {cite}`vaswani2017attention`. In seguito le macchine hanno imparato a
tenere insieme [visione e linguaggio](../VisioneLinguaggio/overview.md) nello
stesso modello, apprendendo quasi tutto con
l’[auto-supervisione](../AutoSupervisione/overview.md), cioè da etichette che
nessuno deve scrivere perché sono già contenute nei dati. La stessa matematica
si è poi adattata ad altre forme di dati: [il suono](../Audio/overview.md), [la
voce](../SpeechRecognition/overview.md), [i
grafi](../GraphNeuralNetwork/overview.md) (nodi e archi), i [sistemi che ti
raccomandano cosa guardare](../SistemiRaccomandazione/overview.md), le [serie
temporali](../SerieTemporali/overview.md), le [equazioni della
fisica](../PINN/overview.md). Accanto alle architetture è cresciuta
l’[efficienza](../Efficienza/overview.md), la disciplina che permette di far
stare in una sola scheda grafica, ed entro un costo sostenibile, un modello che
altrimenti non ci starebbe.

Un'altra domanda è stata come generare dati che non esistono (la foto di un
gatto che non c'è), e non più soltanto come riconoscere quelli che esistono
(questa foto ritrae un gatto). A questa domanda rispondono i modelli
generativi, che il libro presenta in cinque famiglie. I [modelli
latenti](../ModelliLatenti/overview.md) comprimono i dati in poche coordinate,
le variabili latenti, e a partire da queste li ricostruiscono; per generare un
dato nuovo si parte da coordinate nuove. Nelle [GAN](../GAN/overview.md) un
generatore e un discriminatore si addestrano l'uno contro l'altro, finché il
primo produce esempi che il secondo non distingue più da quelli veri. La
[diffusione](../ModelliDiffusione/overview.md) parte dal rumore e lo ripulisce
un poco alla volta. I modelli a [verosimiglianza
esatta](../VerosimiglianzaEsatta/overview.md) sanno dire con un numero quanto è
probabile ogni singolo esempio, ma per riuscirci impongono vincoli stretti
all'architettura. I [modelli a energia](../ModelliEnergia/overview.md), la
quinta famiglia, nascono negli anni Ottanta dalla fisica statistica: assegnano
un'energia bassa alle configurazioni plausibili e alta alle altre. Nel loro
linguaggio si riscrive anche l'addestramento della diffusione, a meno di una
riparametrizzazione.

Accanto alla generazione c'è l'azione. La [ricerca](../Ricerca/overview.md)
esplora i futuri possibili all'interno di regole che conosce; il [reinforcement
learning](../ReinforcementLearning/overview.md) impara agendo, senza che
nessuno gli indichi la risposta giusta per ogni mossa, e spesso senza conoscere
nemmeno le regole del mondo in cui si muove. Le due strade si incontrano in
[AlphaGo](../DeepReinforcementLearning/mcts-alphago.md), una ricerca ad albero
che usa le regole del go ed è guidata da reti addestrate prima sulle partite di
giocatori esperti e poi giocando contro sé stesse. Nel marzo 2016 AlphaGo batte
Lee Sedol per 4 a 1. Gli [agenti](../Agenti/overview.md) di oggi portano
l'azione nei modelli di linguaggio: usano strumenti, si [programmano a
parole](../IngegneriaLLM/overview.md) e a volte lavorano [in
molti](../SistemiMultiAgente/overview.md). Anche i [modelli del
mondo](../WorldModels/overview.md) riguardano l'azione: provano a immaginare le
conseguenze di un'azione prima di compierla.

Restano le architetture nate dal costo dell'attenzione. Per interpretare un
testo un Transformer confronta ogni parola con tutte le altre, e su un testo
lungo il numero di confronti diventa proibitivo. Per evitarlo sono nati
l’[attenzione lineare](../AttenzioneLineare/overview.md) e i [modelli a spazio
di stati](../StateSpaceModel/overview.md), che leggono il testo conservandone
un riassunto di dimensione fissa, invece di rifare ogni volta tutti i
confronti.

`````{tab} Elementare
Queste idee non sono nate nell'ordine in cui le hai incontrate. Alcune sono
molto più vecchie di quanto lasci pensare il posto che occupano nel libro, e
più vecchie anche delle reti che hanno reso famoso il deep learning. I modelli
a energia nascono dalla fisica, nei primi anni Ottanta, e la matematica su cui
poggia il reinforcement learning risale agli anni Cinquanta. L'idea di un
modello del mondo, cioè di una piccola copia della realtà su cui provare le
mosse prima di farle, compare già nel 1943. Dopo il 2012 queste idee hanno
finalmente trovato i dati e le macchine che servivano per farle funzionare.

Altre idee, invece, sono giovanissime: le due reti che si sfidano sono del
2014, e gli agenti che usano strumenti si sono diffusi fra il 2023 e il 2024.
Nel libro stanno una accanto all'altra, come vicini di casa, mentre nella
storia sono nonni e nipoti, perché l'ordine in cui le leggi segue le domande e
non il calendario.
`````

`````{tab} Superiore
I metodi presentati appartengono a epoche molto diverse, e l'ordine
dell'esposizione non ne segue la cronologia. Alcuni risalgono a decenni fa. La
rete di Hopfield è del 1982 {cite}`hopfield1982neural` e l'algoritmo di
apprendimento della macchina di Boltzmann del 1985 {cite}`ackley1985learning`.
Bellman pubblica a partire dal 1952 i fondamenti matematici del reinforcement
learning, e li raccoglie nel libro del 1957 {cite}`bellman1957dynamic`. I
modelli del mondo risalgono al «modello in scala ridotta» della realtà proposto
da Craik nel 1943 {cite}`craik1943nature`, e all'architettura Dyna di Sutton,
che nel 1990 alternava passi reali e passi immaginati
{cite}`sutton1990integrated`. Altri metodi nascono a metà degli anni Dieci (le
GAN nel 2014; la diffusione nel 2015, anche se si afferma dal 2020; AlphaGo nel
2016), e altri ancora si diffondono rapidamente dal 2020 in poi: l'attenzione
lineare e i modelli a spazio di stati, gli agenti costruiti attorno a un
modello di linguaggio, la nuova ondata dei modelli del mondo.

L'indice del libro, infatti, segue le domande e non le date: i modelli a
energia, per esempio, vengono dopo la diffusione, che è nata trent'anni più
tardi.
`````

Gli ultimi capitoli non parlano di architetture ma del mestiere di chi lavora
con i modelli: portarne uno in produzione e mantenerlo in funzione
([MLOps](../MLOps/overview.md)), aprirlo per capire perché ha deciso in un
certo modo ([interpretabilità](../Interpretabilita/overview.md)) e rispondere
delle sue conseguenze ([AI responsabile](../AIResponsabile/overview.md)). Le
conseguenze pongono domande concrete: chi può scoprire che i tuoi dati
sono serviti ad addestrarlo, chi può ingannarlo con una frase nascosta in una
pagina web, quale numero gli abbiamo dato da far salire. Da questa parte del
lavoro dipende se il tuo modello serve a qualcuno o fa danni, e per questo quei
capitoli non sono appendici morali aggiunte in fondo per buona educazione.

Gli argomenti sono molto diversi fra loro, e li separano settant'anni di
storia, dal percettrone di Rosenblatt del 1958, un neurone artificiale che
imparava dagli esempi, ai modelli di oggi. Eppure [sotto la loro varietà
tornano sempre le stesse tre idee]{.pt-matita}.

## Tre fili, un solo tessuto

Se dovessimo riassumere l'intero libro in tre parole, sceglieremmo dati,
rappresentazioni e ottimizzazione. Sono i fili che attraversano quasi ogni
capitolo, dal più elementare al più avanzato ({numref}`fig-fili-conduttori`).

```{figure} ../figures/fili-conduttori.svg
:name: fig-fili-conduttori
:alt: "Un asse orizzontale mostra l'arco del libro con cinque tappe (Matematica, Machine learning, Reti neurali, Deep learning, Generativi e RL); sotto, tre linee parallele colorate rappresentano i fili conduttori: Dati, Rappresentazioni, Ottimizzazione."
:width: 90%

Da sinistra a destra i modelli cambiano e diventano capaci di rappresentare
cose sempre più complicate, ma sotto di loro scorrono sempre gli stessi tre
fili. I capitoli su produzione, interpretabilità e responsabilità non stanno su
questo asse, perché riguardano tutti i modelli.
```

I dati vengono prima di tutto, perché quasi tutto ciò che un modello sa del
mondo lo impara dagli esempi su cui è addestrato. Il resto lo ha scritto il
progettista nella forma del modello, nella funzione di perdita o nell'ambiente
in cui il modello si allena: la simmetria di una convoluzione, l'equazione di
una PINN, le regole di un gioco. L'introduzione ha paragonato i dati
all'ossigeno, e adesso che il percorso è finito il paragone si può rendere più
preciso. L'ossigeno è lo scarto di una forma di vita diversa dalla nostra, e
noi siamo diventati ciò che siamo imparando a respirarlo. Allo stesso modo i
dati sono lo scarto del nostro passaggio nel mondo digitale, e ogni famiglia di
modelli del libro è costruita per respirarne una forma: le reti convoluzionali
le immagini, i Transformer il testo, le reti su grafo le relazioni fra entità.
Cambia il polmone, ma l'aria è sempre la stessa.

Per questo il libro insiste su aspetti che, accanto alle architetture, sembrano
noiosi: come si dividono i dati, che cosa succede quando cambiano mentre il
modello è in uso, chi li ha lasciati e se era d'accordo. Contano perché [un
modello addestrato su dati distorti impara la distorsione con tutta la
precisione di cui è capace]{.pt-matita}.

Le **rappresentazioni apprese** sono il cuore del discorso, e sono ciò che il
deep learning ha cambiato più di ogni altra cosa. Oggi a scegliere le
caratteristiche con cui un modello descrive un esempio non è più una persona,
ma l'addestramento, uno strato dopo l'altro.

`````{tab} Elementare
Per decenni, per far riconoscere un gatto a un computer, un esperto doveva
elencargli a mano che cosa guardare: i baffi, le orecchie a punta, la forma
degli occhi. La svolta del deep learning è stata smettere di dettare quella
lista. Diamo alla rete milioni di foto e la lasciamo *scoprire da sola* quali
dettagli contano. I primi strati della rete imparano a riconoscere i bordi,
quelli successivi le forme, gli ultimi gli oggetti interi, e questa gerarchia
non gliel'ha imposta nessuno. La capacità di costruirsi le proprie "lenti" per
guardare i dati è ciò che chiamiamo rappresentazione appresa.

Le lenti mettono anche in ordine ciò che guardano. Viste attraverso di esse,
due foto di gatti finiscono vicine anche se una è stata scattata in giardino e
l'altra sul divano, mentre la foto di un camion finisce lontana da tutte e due.
Le stesse lenti servono poi anche per un lavoro diverso da quello per cui sono
nate, come distinguere le razze dei cani, senza bisogno di ricominciare da
capo.

L'esperto, però, non è uscito di scena. Invece di scrivere la lista dei
dettagli, costruisce l'apparecchio in cui le lenti verranno montate, cioè la
forma della rete: quanti strati ha e come sono collegati. È lui a decidere che
lo stesso dettaglio si cerchi con la stessa lente in ogni punto della foto, e
non solo dove compariva negli esempi. Allo stesso modo può stabilire che una
rete che legge un elenco di amicizie dia la stessa risposta in qualunque ordine
gli amici siano elencati. Queste regole sono scritte nella forma della rete:
valgono già prima che la rete abbia visto un solo esempio, e qualunque lente
impari in seguito le rispetta. Sul bordo della foto la prima regola vale un po’
meno, perché lì una parte della lente cade fuori dall'immagine.
`````

`````{tab} Superiore
Consideriamo una rete profonda di $L$ strati. La rete è la funzione composta
$f_\theta = f^{(L)} \circ \dots \circ f^{(1)}$, che trasforma l'input grezzo
$\mathbf{x}$ in una sequenza di rappresentazioni intermedie sempre più
astratte. Gli strati nascosti producono *feature apprese*, cioè coordinate in
uno spazio latente in cui esempi semanticamente simili si trovano vicini. Su
questo principio si fondano gli *embedding*, ed è per questo che una sola rete
pre-addestrata si può adattare a molti compiti.

Il feature engineering manuale del machine learning classico non è sparito, ma
si è diviso fra due destinazioni, che il libro tratta in capitoli diversi. Una
parte è stata assorbita in $\theta$ e affidata all'ottimizzazione, ed è di
solito l'unica di cui si parla. L'altra si è spostata nell’architettura, sotto
forma di bias induttivo.

Nella convoluzione, ad esempio, i pesi sono condivisi fra le posizioni, e per
questo la mappa delle attivazioni è equivariante alla traslazione: se il motivo
si sposta, l'attivazione si sposta con esso. La mappa è equivariante, non
invariante: l'invarianza, quando c'è, viene dalla testa della rete, attraverso
il pooling globale ({doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>`). Analogamente,
un'aggregazione simmetrica fra i vicini rende una rete su grafo equivariante
alla permutazione dei nodi, e invariante se la risposta riguarda il grafo
intero. In entrambi i casi si tratta di proprietà della forma della funzione,
vere per ogni valore di $\theta$ e anche a rete non addestrata, ma non con la
stessa estensione. La permutazione è rispettata esattamente; la traslazione
solo lontano dal bordo, dove la cornice di zeri la rompe, e, se il passo è
maggiore di uno, solo per gli spostamenti multipli del passo. Queste proprietà
non sono state imparate: le ha scritte a mano il progettista prima che
l'ottimizzazione cominciasse.
`````

L’**ottimizzazione**, il terzo filo, è ciò che rende possibile tutto questo,
perché apprendere significa quasi sempre cercare i parametri che minimizzano
una funzione di perdita, cioè una misura dell'errore.

`````{tab} Elementare
Su un vecchio mixer audio regoli le manopole per far suonare bene una canzone:
giri un po’ una manopola, ascolti se il suono è migliorato e correggi.
Addestrare un modello è la stessa cosa, ma con milioni di manopole. A ogni
passo il modello misura quanto ha sbagliato e sposta di poco ciascuna manopola,
nella direzione che riduce l'errore. Spesso alla misura dell'errore si aggiunge
una piccola multa per le manopole girate troppo, che tiene sobria la
regolazione. Ripetuto abbastanza volte, il procedimento funziona.

Su un mixer vero scopri la direzione giusta provando, ma con milioni di
manopole non finiresti mai. Il modello, invece, la calcola. Per ogni manopola
si chiede "se la giro di pochissimo verso l'alto, l'errore sale o scende, e di
quanto?", e ottiene tutte le risposte insieme con un solo calcolo, invece che
con milioni di tentativi. L'insieme di queste risposte è il gradiente, e il
procedimento che le ottiene tutte in una sola passata è la
[retropropagazione](../RetiNeurali/backpropagation.md), senza la quale niente
di tutto questo sarebbe possibile.

Il modello si ferma quando nessun piccolo giro migliora più il suono, ma la
regolazione a cui arriva non dà necessariamente il suono più bello che il mixer
possa produrre. Con le manopole in una posizione del tutto diversa potrebbe
uscire qualcosa di migliore, e per arrivarci bisognerebbe prima peggiorare. Con
milioni di manopole, però, il problema più serio è un altro: le hai regolate
ascoltando una canzone, mentre ti interessa come suoneranno le prossime. Per
questo spesso ci si ferma prima, appena una canzone di prova, tenuta da parte,
comincia a suonare peggio.

Non tutti i modelli imparano al mixer. Alcuni lavorano in coppia, uno che
inventa e uno che smaschera, e invece di un errore sempre più basso cercano un
equilibrio fra i due. Altri devono procurarsi gli esempi agendo, e il materiale
su cui si esercitano cambia mentre imparano. Quasi tutti, comunque, cercano la
soluzione migliore secondo una misura: a cambiare è la misura, non la ricerca.
Qualche metodo, però, non ha affatto una misura da migliorare: raggruppa i dati
che si somigliano seguendo una regola fissa, un passo dopo l'altro, e guarda
che cosa ne esce.
`````

`````{tab} Superiore
La formulazione che copre la maggior parte del libro è la minimizzazione del
rischio empirico su un campione etichettato:

$$
\theta^\star = \arg\min_{\theta}\ \mathcal{L}(\theta)
= \arg\min_{\theta}\ \frac{1}{m}\sum_{i=1}^{m} \ell\big(f_\theta(\mathbf{x}^{(i)}),\, y^{(i)}\big),
$$

dove $\theta$ sono i parametri, $\mathcal{L}$ la perdita media sull'insieme,
$\ell$ la perdita sul singolo esempio, $f_\theta$ il modello, e
$\mathbf{x}^{(i)}$, $y^{(i)}$ l'input e il target dell’$i$-esimo degli $m$
esempi di addestramento, secondo la convenzione fissata nella [sezione
sull'apprendimento
supervisionato](../MachineLearning/apprendimento-supervisionato.md). A questa
media si aggiunge spesso un termine di regolarizzazione $\lambda R(\theta)$,
come il weight decay o le penalità della ridge e del lasso, che sposta il
minimo senza cambiare la natura del problema. Anche l'aggettivo «etichettato»
va inteso in senso ampio. Nel pre-addestramento auto-supervisionato l'etichetta
esiste, ma non la scrive nessuno: è il token successivo in un modello
autoregressivo, la parte nascosta dell'input in un modello mascherato, l'altra
vista dello stesso esempio in un modello contrastivo.

Qualunque sia $f_\theta$, per i modelli differenziabili il metodo generale è la
discesa del gradiente stocastica, dalla regressione lineare (che ha anche una
soluzione in forma chiusa) al Transformer. Su una rete profonda la perdita non
è convessa, e sotto ipotesi precise sul passo e sulla regolarità di
$\mathcal{L}$ la discesa si avvicina a un punto stazionario, che non è
necessariamente un minimo e tanto meno il minimo globale ({doc}`sezione su
analisi e ottimizzazione </Matematica/analisi-ottimizzazione>`). In pratica
l'addestramento si interrompe prima, per limiti di budget o quando l'errore di
validazione smette di diminuire. In una rete sovraparametrizzata, poi, i valori
dei parametri che azzerano o quasi la perdita di addestramento sono moltissimi
(la rete impara perfino etichette assegnate a caso), e la domanda pratica
diventa quale di essi generalizzi: è la questione aperta della [sezione sulle
garanzie e le reti](../TeoriaApprendimento/garanzie-e-reti.md).

Questa formulazione, tuttavia, non copre tutto il libro, e le eccezioni
mostrano dove smette di valere. Le GAN ne sono escluse, perché l'ottimizzazione
simultanea di un gioco minimax non equivale alla minimizzazione di una singola
funzione; questo contribuisce alla loro instabilità, insieme ai gradienti che
svaniscono quando il discriminatore diventa troppo accurato. Ne è escluso anche
il reinforcement learning, in cui la distribuzione dei dati dipende dalla
politica che si sta cercando e l'obiettivo è massimizzare un ritorno atteso.
Perfino nella variante offline, in cui esiste un campione fisso di traiettorie,
l'obiettivo resta un ritorno e non una media della perdita su coppie di input
e target. Restano fuori anche i
modelli a energia: la verosimiglianza che vorrebbero massimizzare contiene una
funzione di partizione che non si sa calcolare, e si ripiega su surrogati come
lo score matching.

Nemmeno sul versante classico la copertura è totale. Per $k$-means esiste
almeno un obiettivo, l'inerzia, che però l'algoritmo di Lloyd minimizza solo
localmente. DBSCAN è una procedura basata sulla densità e il clustering
gerarchico una fusione greedy, e nessuno dei due è il minimo di un obiettivo
globale. Anche un albero di decisione cresce con split localmente ottimi, e non
minimizzando una funzione definita sull'albero finito.

Resta vero che quasi tutti sono problemi di ottimizzazione, ed è questo a
tenere insieme il libro. Da una famiglia all'altra cambia la natura
dell'obiettivo: una somma su un campione, un equilibrio fra due giocatori, un
ritorno atteso lungo traiettorie generate dal modello stesso, una
verosimiglianza intrattabile. DBSCAN, il clustering gerarchico e gli alberi di
decisione restano fuori, perché non minimizzano un obiettivo globale.
`````

## Dove sta andando

Per capire dove va un campo di ricerca non serve sapere quale modello sia oggi
il migliore, perché la risposta cambia nel giro di pochi mesi; [serve sapere
che cosa succede quando a un modello si danno più risorse]{.pt-matita}.

Tre grafici mostrano quanto migliora un modello quando gli si danno più potenza
di calcolo, più dati o più parametri. In ciascuno una retta descrive l'errore
che il modello commette (la *loss*: più è bassa, meglio è) al crescere di una
delle tre risorse, mentre le altre due sono abbastanza abbondanti da non
limitarlo. In nessuno dei tre grafici la retta si piega verso l'orizzontale:
nel tratto misurato manca il cosiddetto "ginocchio", cioè un punto oltre il
quale aggiungere risorse smette di servire.

```{figure} ../figures/scaling-laws-2020.svg
:name: fig-leggi-di-scala-tre
:alt: "Tre grafici affiancati, tutti in scala logaritmica su entrambi gli assi e senza numeri sugli assi. In ciascuno la loss cala come una retta discendente al crescere rispettivamente del calcolo (allocato al meglio, come dice l'etichetta dell'asse), della quantità di dati e del numero di parametri; accanto a ogni retta l'esponente della legge di potenza: meno 0,050 per il calcolo, meno 0,095 per i dati, meno 0,076 per i parametri. Nessuna delle tre rette mostra un ginocchio o un punto di arresto."
:width: 100%

Ogni retta corrisponde a una risorsa. Gli assi sono in scala logaritmica: un
passo lungo l'asse non aggiunge una quantità, ma la moltiplica per dieci. Una
retta discendente vuol dire che, per ridurre ancora un poco la loss, la risorsa
va moltiplicata, non aumentata di poco. Il numero accanto a ogni retta è
l'esponente della sua legge di potenza, e dice di quanto si riduce la loss
quando la risorsa si moltiplica per dieci: il fattore è dieci elevato a quel
numero. Per il calcolo il fattore è $10^{-0{,}050} \approx 0{,}89$, cioè la
loss scende a poco meno di nove decimi del valore precedente; per i dati è
0,80, quattro quinti; per i parametri è 0,84, poco più di cinque sesti. La
retta più ripida è quella dei dati, ma le tre rette non si possono confrontare
direttamente: moltiplicare per dieci i dati di un modello che conserva la
stessa dimensione non produce quel guadagno. Lo schema è ridisegnato sugli
esponenti misurati da Kaplan e colleghi nel 2020. Nel primo pannello il calcolo
è quello «allocato al meglio», cioè impiegato, per ogni budget, con la
dimensione del modello e la durata di addestramento che danno il risultato
migliore.
```

L'assenza di un ginocchio in {numref}`fig-leggi-di-scala-tre` ha orientato la
ricerca degli anni successivi, ma ha un limite: quelle rette descrivono
soltanto il tratto che qualcuno ha misurato. Gli stessi autori di quelle misure
scrivono che prima o poi la discesa deve fermarsi. Il linguaggio naturale ha
infatti un'entropia non nulla, cioè un testo scritto da esseri umani contiene
una quota di imprevedibilità che nessun modello potrà mai eliminare
{cite}`kaplan2020scaling`. Questa quota fa da pavimento alla loss, che sotto di
essa non scende. La sua altezza si può stimare, non misurare, e la stima
cambia con il testo e con il modo in cui lo si suddivide in token.

Quelle rette, poi, non dicono niente su due aspetti. Il primo è che i dati non
sono infiniti: secondo una stima del 2022, rivista nel 2024, se le tendenze
attuali proseguono i modelli verranno addestrati su raccolte grandi quanto
tutto il testo umano pubblico fra il 2026 e il 2032 {cite}`villalobos2022run`.
Il secondo è che le rette riguardano soltanto il pre-addestramento, mentre una
parte del miglioramento più recente viene da un'altra risorsa: il calcolo
impiegato al momento della risposta dai modelli che ragionano a lungo prima di
rispondere ({doc}`sezione su tendenze e
limiti </Transformers/tendenzefuture>`).

Nel 2021 un rapporto di Stanford dava un nome al modo di costruire i modelli
che stava diventando la regola: *foundation model*, cioè modello di fondazione
{cite}`bommasani2021opportunities`. Quel modo di costruirli conta oggi più che
mai, ma il nome è sempre meno utile: se quasi tutti i modelli si costruiscono
così, non serve più a distinguerli. Nel libro l'idea non ha nemmeno un capitolo
suo, e si trova in quello sui Transformer, divisa fra [addestrare un modello su
tutto il testo del web](../Transformers/llm.md) e [adattarlo poi a quello che
deve fare](../Transformers/post-training.md).

Al posto delle profezie, qui si descrivono i fronti su cui si lavora adesso: è
un'affermazione molto più modesta di una previsione su come andrà a finire, ma
in compenso si può verificare. È la parte del libro che invecchia più in
fretta, perché è scritta al presente, e il presente è l'autunno del 2026: va
letta come una fotografia con la sua data, non come una previsione.

`````{tab} Elementare
Oggi, per i testi e per le immagini, di solito non si addestra più un modello
nuovo per ogni problema. Se ne addestra *uno solo*, enorme, su una montagna di
testi o di immagini, e poi lo si adatta con poco sforzo a mille compiti
diversi: o lo si addestra ancora un poco su qualche migliaio di esempi del
compito nuovo, o semplicemente gli si spiega a parole che cosa si vuole. Il
modello diventa così una base unica su cui si costruisce tutto, un po’ come una
persona con una solida cultura generale che, con una breve formazione, impara
mestieri molto diversi.

Le domande aperte oggi non sono più quelle di una volta, quando ci si chiedeva
ancora se una macchina potesse riconoscere un gatto in una foto: a quella
domanda si è risposto, a queste no. Sono quattro, e per nessuna basta costruire
modelli più grandi.

La prima riguarda il costo del calcolo. Per interpretare un testo, un
Transformer confronta fra loro tutte le sue parole, e il numero di confronti
cresce con il quadrato della lunghezza: se il testo raddoppia, quella parte del
calcolo si moltiplica per quattro. Su un testo corto è un costo fra i tanti, e
lo resta più a lungo di quanto quel quadrato lasci temere: supera tutti gli
altri messi insieme solo a partire da qualche decina di migliaia di parole.
Prima ancora si riempie la memoria della scheda grafica, dove il modello
conserva un appunto per ogni parola già letta, ma questo è un problema diverso.
Per ridurre il costo è in corso una vera gara, di cui si occupano il
{doc}`capitolo sull'efficienza </Efficienza/overview>` e i due capitoli sulle
architetture nate apposta, l'attenzione lineare e i modelli a spazio di stati.

La seconda è se un modello capisce o indovina, perché un modello che risponde
bene non ha necessariamente capito: può aver trovato una scorciatoia. Alcune
scorciatoie si scoprono dall'esterno, modificando la domanda e osservando che
cosa cambia nella risposta:
è il caso del riconoscitore di lupi che in realtà guardava la neve sullo
sfondo. Per scoprire le altre bisogna guardare dentro il modello, e non è
facile. Ciò che il modello sa non è scritto in chiaro da nessuna parte, ma è
distribuito su miliardi di numeri, e un singolo pezzo della rete si attiva per
cose che fra loro non hanno niente in comune. Chi ci prova da qualche anno è
riuscito a leggere alcuni pezzi, mai un modello grande per intero.

La terza è se ci si può fidare di un agente. Supponiamo che un agente lavori da
solo per venti passi di fila, e che ogni passo gli riesca 95 volte su 100.
Quante volte gli riescono tutti e venti? Per rispondere si moltiplicano le
probabilità, perché ogni passo aggiunge una condizione da soddisfare: il
prodotto di venti fattori uguali a 0,95 è 0,3585, cioè appena 36 volte su 100.
Questo calcolo, però, suppone che un solo inciampo rovini tutto e che i venti
passi non si influenzino fra loro, e per un agente vero nessuna delle due
ipotesi vale. Se l'agente si accorge dell'errore e torna indietro, il risultato
migliora; se i passi si influenzano, il risultato può essere molto migliore o
molto peggiore.

Lo si vede contando gli inciampi. In cento prove ogni passo inciampa cinque
volte, e gli inciampi sono cento in tutto. Se cadono sempre in prove diverse,
ne rovinano cento, una per una, e nessuna prova arriva in fondo; se cadono
tutti nelle stesse cinque prove, perché i passi sbagliano insieme per la stessa
ragione, le altre novantacinque riescono senza intoppi. Il 36 su 100 è quindi
il caso di riferimento, non il peggiore. Resta il fatto che ogni passo in più
aggiunge una condizione da soddisfare, ed è per questo che i compiti lunghi
rimangono difficili.

La quarta è quanto consumano questi modelli. Addestrarli e farli funzionare
richiede energia elettrica, acqua per raffreddare i computer e chip che
pochissime aziende al mondo sanno fabbricare. Già nel 2024 i centri di calcolo,
non solo quelli dell'AI, usavano l’1,5 per cento di tutta l'elettricità
mondiale, e secondo una stima entro il 2030 il loro consumo sarà più che
raddoppiato. In fondo la questione è politica prima che tecnica, perché i
modelli più grandi li costruisce soltanto chi può sostenere questi costi, e
sono quindi in pochi a decidere come sono fatti e a che cosa servono.

Accanto alle quattro domande c'è una scommessa, una sola: i modelli del mondo.
Un modello normale impara che cosa viene di solito dopo che cosa; un modello
del mondo prova invece a imparare le regole con cui una cosa ne provoca
un'altra, e per questo può immaginare come andrebbe a finire una mossa che non
ha mai visto fare. Chi ci scommette di più pensa che i modelli di oggi, per
quanto grandi, senza questa capacità non arriveranno lontano. Altri rispondono
che un modello addestrato soltanto a prevedere la mossa successiva si
costruisce già da solo, in parte, una mappa del proprio mondo.
`````

`````{tab} Superiore
Un foundation model si costruisce in due fasi: il pre-addestramento
auto-supervisionato su corpora enormi, seguito dall'adattamento tramite
fine-tuning o prompting {cite}`bommasani2021opportunities`. Le *scaling laws*
hanno mostrato che la cross-entropy loss diminuisce in modo prevedibile al
crescere di parametri, dati e calcolo {cite}`kaplan2020scaling`, e Hoffmann e
colleghi ne hanno poi corretto la conclusione operativa sulla ripartizione
delle risorse fra parametri e dati {cite}`hoffmann2022training`.

Il pavimento, invece, si può solo stimare. Kaplan e colleghi, incrociando la
legge del calcolo con quella dei dati, individuano un punto, a una loss di
circa 1,7 nat per token, prima del quale le loro leggi devono smettere di
valere; avvertono che questi valori sono molto incerti, e congetturano che
quella loss sia una stima grezza dell'entropia per token del linguaggio
naturale. L'adattamento di Hoffmann e colleghi fornisce un termine irriducibile
$E \approx 1{,}69$, la rianalisi di Besiroglu e colleghi $E \approx 1{,}82$
{cite}`besiroglu2024chinchilla` ({doc}`sezione sulle leggi di
scala </Transformers/llm>`). Sono valori legati a un corpus e a un
tokenizzatore, e non si trasferiscono da un testo all'altro. Che a una loss più
bassa corrispondano *capacità* nuove è un'affermazione diversa, e più fragile:
è la questione delle abilità emergenti, che la stessa sezione discute insieme
al dubbio, motivato, che siano in buona parte un artefatto della metrica
scelta. Le leggi di scala, in ogni caso, non promettono che *scalare* basti a
risolvere tutto, e non per caso i quattro fronti aperti sono proprio quelli in
cui scalare non basta.

Il primo fronte è l'efficienza dell'attenzione. Sui contesti lunghi il costo
quadratico dell'attenzione diventa il vincolo economico dominante, ma la soglia
oltre la quale un contesto si può dire lungo va calcolata, perché la notazione
asintotica la fa sembrare più vicina di quanto sia. Detta $n$ la lunghezza del
contesto in token e $d$ la dimensione del modello, per strato l'attenzione
richiede $2n^2d$ moltiplicazioni: $n^2 d$ per i punteggi
$\mathbf{Q}\mathbf{K}^\top$ e altrettante per combinare i valori. Tutto il
resto ne richiede $12nd^2$: $4nd^2$ per le quattro proiezioni (query, chiavi,
valori, uscita), tutte $d \times d$, e $8nd^2$ per il feedforward, la cui
dimensione interna è per convenzione $4d$. I due termini si equivalgono dove
$2n^2d = 12nd^2$, cioè a $n = 6d$. In un decoder che elabora il contesto tutto
insieme, dove la maschera causale rende inutile metà dei punteggi e, con loro,
metà della combinazione dei valori, la soglia raddoppia a $n = 12d$, che è la
regola scritta anche in {cite}`kaplan2020scaling`. Con un $d$ di qualche
migliaio la soglia cade comunque a decine di migliaia di token, e al di sotto
il collo di bottiglia aritmetico sta altrove.

Al di sotto della soglia, invece, il collo di bottiglia di memoria c'è già. Con
un'attenzione a teste piene la cache di chiavi e valori conserva
$2\,n_{\text{strati}}\,d$ numeri per token, cresce linearmente con $n$ e va
mantenuta per ogni sequenza del batch: per un modello da sette miliardi di
parametri a 16 bit occupa mezzo megabyte per token, e circa 2 GB per una
finestra di 4.096 token ({doc}`sezione sulla KV cache </Transformers/llm>`).
Questo vincolo stringe molto prima di quello aritmetico, e va tenuto distinto
da esso. Da qui nascono l'attenzione lineare e i modelli a spazio di stati, che
sostituiscono l'attenzione softmax con calcoli in forma ricorrente, il cui
stato occupa una memoria costante rispetto alla lunghezza. Le architetture
ibride alternano i due tipi di strato: il costo resta quadratico, perché rimane
qualche strato ad attenzione piena, ma la costante moltiplicativa è più
piccola.

Il secondo fronte è la comprensione del modello. Le spiegazioni locali
perturbano l'ingresso e osservano che cosa cambia nell'uscita, e in questo modo
trovano dall'esterno scorciatoie come quella del classificatore di husky e lupi
che guardava la neve {cite}`ribeiro2016why`; descrivono però il calcolo senza
leggerlo. L'interpretabilità meccanicistica prova invece a leggere i circuiti
contenuti nei pesi. È lo strumento più diretto per distinguere una risposta
corretta da una risposta corretta *per il motivo giusto*, perché guarda dentro
il modello invece di fermarsi al suo comportamento. Si tratta però di un campo
giovane: che le feature estratte siano davvero monosemantiche resta un giudizio
formulato su un campione, e nessuno ha ancora letto per intero un modello di
grande scala ({doc}`sezione su attribuzione e interpretabilità
meccanicistica </Interpretabilita/attribuzione-e-meccanicistica>`).

Il terzo fronte è l'affidabilità degli agenti. Quando si compongono più passi,
gli errori si accumulano: detta $p$ la probabilità di sbagliare un singolo
passo e $T$ la lunghezza della traiettoria, se i passi sono indipendenti e ogni
errore è fatale la probabilità di arrivare in fondo senza errori è $(1-p)^T$,
che precipita al crescere della lunghezza. Le due ipotesi vanno dichiarate,
perché nessuna delle due vale per un agente vero: i passi sono correlati, e la
riflessione e il re-planning recuperano una parte degli errori.

Quel valore, però, è un caso di riferimento e non il caso peggiore. Se ogni
errore resta fatale e la probabilità $p$ di sbagliare un singolo passo è
fissata, la correlazione può portare l'esito in qualunque punto fra
$\max(0,\,1-Tp)$, se i fallimenti si escludono a vicenda, e $1-p$, se si
verificano tutti insieme. Con $p = 0{,}05$ e $T = 20$ questo intervallo diventa
$[0;\ 0{,}95]$, e il valore $0{,}3585$ del caso indipendente cade al suo
interno. Resta comunque la conclusione pratica che essere bravi in un singolo
passo non basta. Anche misurare l'affidabilità è difficile. Per valutare un
agente bisogna giudicare una traiettoria e non una risposta, distinguendo il
successo raggiunto per la strada giusta da quello ottenuto per caso. Bisogna
poi ripetere le prove, perché lo stesso tasso di successo per tentativo dà un
pass@$k$ quasi perfetto e un pass$^k$ (tutti e $k$ i tentativi riusciti) molto
basso {cite}`yao2024taubench` ({doc}`sezione su architetture e
valutazione </Agenti/architetture-e-valutazione>`).

Il quarto fronte sono i vincoli fisici. L'energia, l'acqua, il silicio e la
loro concentrazione nelle mani di pochi attori fanno di questo fronte un
problema di politica industriale più che tecnico. Per l'insieme dei centri
dati, non solo per quelli dell'AI, l'Agenzia internazionale dell'energia stima
un consumo di circa 415 TWh nel 2024, pari all’1,5% dell'elettricità mondiale, e
di circa 945 TWh nel 2030 nello scenario di base {cite}`iea2025energy`.
Quest'ultima è una previsione, e le cifre di questo campo sono quasi tutte
stime ({doc}`sezione su energia e impronta </MLOps/energia-e-impronta>`).

C'è poi una direzione che è più una scommessa che una tendenza, una sola e
dichiarata come tale: i modelli del mondo, che imparano la dinamica
dell'ambiente invece delle sole correlazioni presenti nei dati. È la posizione
di Yann LeCun, secondo cui i modelli di linguaggio autoregressivi, per quanto
grandi, non basteranno {cite}`lecun2022path`. Il {doc}`capitolo sui modelli del
mondo </WorldModels/overview>` espone questa posizione insieme alle obiezioni
di chi non è d'accordo, e discute se un modello addestrato a prevedere soltanto
il token successivo non si costruisca già una rappresentazione del proprio
mondo.
`````

## Il mondo digitale come campo di casa

Prima o poi la domanda arriva, di solito a cena: è più intelligente di noi?

Posta così, la domanda non ha risposta, e non per prudenza: le manca il *dove*.
È come chiedere se un pesce si muova meglio di un uomo. In acqua il pesce vince
senza sforzo, su un prato perde senza appello: i due sono gli stessi, ma
cambiando il luogo la risposta si rovescia.

L'acqua in cui queste macchine nuotano è il mondo digitale, dove tutto ha già
la forma che serve loro. Ogni cosa è già un numero, e non bisogna andare a
misurarla. Ogni singola prova costa pochissimo e si può ripetere un miliardo di
volte (semmai è l'insieme di quel miliardo di prove a pesare sui costi
dell'energia). In molti casi, poi, non serve chiedere il giudizio a nessuno,
perché è già contenuto nel materiale: una partita finita dice chi ha vinto, un
programma che non supera i suoi test lo rivela alla prima esecuzione, e in una
frase basta nascondere la parola successiva e chiedere di indovinarla, che è il
procedimento visto nell'introduzione. Infine, sbagliare mentre si impara non
rompe niente, perché si può ricominciare.

Gli scacchi, il go, il codice dei programmi e la previsione della parola
successiva sono mondi fatti di questa sostanza, ed è lì che sono arrivati per
primi i risultati che hanno fatto notizia. Non tutto il digitale, però, è così:
se una risposta sia utile, o un'immagine riuscita, nel materiale non è scritto,
e a giudicarlo è ancora una persona, nel lavoro del
[post-addestramento](../Transformers/post-training.md). Torna qui l'immagine
dell'aria: nel mondo digitale i dati abbondano, costano poco e spesso portano
con sé il proprio giudizio, e lì un polmone respira a pieno.

Non è una gara alla pari: [è una partita in casa, e buona parte del vantaggio
viene dal terreno, non dall'intelligenza]{.pt-matita}.

Questa, però, è un'interpretazione, e c'è chi ne dà un'altra. Chi parte dalle
leggi di scala, dove le rette non si piegano, risponde che il terreno indica
soltanto da dove si è cominciato, cioè dove era più facile misurare. Secondo
questa lettura un'abilità sviluppata al chiuso, con abbastanza dati e
calcolo, esce poi all'aperto e serve anche lì. Una parte della questione si può
già misurare. I modelli che ragionano si addestrano con il rinforzo sul terreno
di casa, cioè su problemi di matematica e di codice in cui la risposta si
controlla automaticamente, ed è controverso se questo addestramento insegni
strade nuove o metta soltanto in ordine quelle che il modello già conosceva.
Due misure del 2025 danno risposte diverse a seconda di quanto, e su che cosa,
si addestra ([sezione sul dibattito attorno al
rinforzo](../AutoSupervisione/dibattito-rl.md)). Il resto non si stabilisce
discutendone, ma osservando che cosa succede quando la partita si sposta
all'aperto.

All'aperto il quadro si rovescia, e lo si osserva da decenni. Un computer ha
battuto il campione del mondo di scacchi nel 1997, mentre costruire il braccio
che sposta i pezzi sulla scacchiera è rimasta la parte difficile. Nel 1988 Hans
Moravec lo formulò così: dare a un computer le prestazioni di un adulto in un
test di intelligenza, o a dama, è relativamente facile; dargli le capacità di
un bambino di un anno nel percepire e nel muoversi è difficile o impossibile
{cite}`moravec1988mind`. È il cosiddetto **paradosso di Moravec**.

Moravec attribuiva la differenza ai tempi dell'evoluzione: nel vedere e nel
muoverci abbiamo alle spalle un miliardo di anni di esperienza, mentre il
pensiero astratto è un'acquisizione recente, forse di meno di centomila anni. È
una spiegazione convincente, e per questo circola; ma la spiegazione è una cosa
e l'osservazione un'altra. Secondo Arvind Narayanan, che nel gennaio 2026 ha
provato a verificare l'osservazione, nemmeno questa è mai stata messa alla
prova:
nessuno ha preso un campione di compiti, misurato quanto sono difficili per noi
e per una macchina, e controllato se le due difficoltà vadano insieme.

Il difetto, osserva Narayanan, sta nel campione. La ricerca si occupa dei
compiti in cui la differenza fra noi e la macchina esiste, e trascura sia
quelli facili per entrambi (quanto è luminosa una foto, come si gioca a tris)
sia quelli difficili per entrambi; guardando solo i compiti rimasti, il
paradosso compare per forza {cite}`narayanan2026moravec`.

Quando la differenza c'è, il terreno la spiega in modo più semplice, e in parte
lo suggerisce lo stesso Narayanan: forse a deciderla è il verificatore, cioè un
modo di sapere subito e con precisione se un risultato è buono. Negli
scacchi un programma può giocare milioni di partite e sapere ogni volta, senza
ambiguità, com'è finita; di un ragionamento giuridico nessuno può dire
altrettanto. Dove il giudizio è già contenuto nel materiale si impara in
fretta; dove bisogna andarlo a cercare nel mondo, no. Anche questa è
un'ipotesi, quella che il percorso del libro permette di formulare.

Da qui nasce la tentazione di rilassarsi, perché a noi resterebbe il mondo
vero. È una conclusione giusta solo a metà, perché intanto il campo da gioco si
allarga.

Ogni sensore, ogni telecamera, ogni pagamento tracciato prende un pezzo di
mondo vero e lo trasforma in numeri, cioè lo porta dentro il campo di casa
delle macchine. È l'altra faccia dello scarto di cui parlava l'introduzione:
ciò che lasciamo dietro di noi è l'aria che le macchine respirano, ma anche il
terreno su cui giocano. La robotica è il tentativo di portare la partita
all'aperto, e lì la differenza si vede a occhio nudo. Una prova dura il tempo
reale che richiede, il braccio si consuma, i sensori percepiscono il mondo con
il loro rumore, e una caduta non si annulla premendo un tasto. Questo elenco
non è una previsione sulla robotica: spiega perché lì ogni tentativo costa più
che al chiuso, e un giorno costerà meno solo se uno di questi elementi sarà
cambiato.

Una strada esiste già, ed è il simulatore. Il robot impara in un mondo finto,
dove le prove sono infinite e le cadute non rompono niente: in questo modo un
robot a quattro zampe, simulato in migliaia di copie che si allenano insieme,
arriva a camminare su terreno piano in meno di quattro minuti di addestramento,
e su terreno accidentato in venti {cite}`rudin2022learning`. Il costo, allora,
si sposta nello scarto fra simulatore e mondo, il *sim-to-real gap*: attriti,
ritardi dei motori e rumore dei sensori che il simulatore non riproduce mai del
tutto ([sezione sul controllo
continuo](../DeepReinforcementLearning/controllo-continuo.md)).

Ciò che resta nostro non è un elenco di compiti, perché un elenco si riduce di
una voce ogni volta che un pezzo di mondo diventa numeri e qualcun altro
comincia a giocarci. È un mestiere, e ha due parti: rispondere di una scelta, e
decidere quale partita giocare.

In italiano il verbo «rispondere» ha due sensi: dare una risposta e assumersene
le conseguenze. Una macchina sa dare risposte, e spesso le dà bene, ma non sa
assumersene le conseguenze. Non perché le manchi qualcosa di misterioso: quando
una decisione provoca un danno, davanti a chi l'ha subìto deve presentarsi
qualcuno che possa scusarsi, risarcire e cambiare le regole, e quel qualcuno è
sempre una persona o un'organizzazione fatta di persone. Vale anche per
un'azienda, che di per sé non ha né volto né braccia: la responsabilità non si
trova, si assegna, e la si assegna a chi può sostenerla.

L'altra metà del mestiere è decidere quale partita giocare. A un sistema si
assegna un punteggio da far salire, e il sistema lo fa salire con una costanza
che noi non abbiamo: se il punteggio è «quanti minuti resti a guardare»,
diventerà bravo a tenerti davanti allo schermo. L'ottimizzazione non decide se
quello sia il numero giusto da far salire, perché il punteggio glielo assegna
qualcun altro; e quando il punteggio è soltanto un sostituto di ciò che
si voleva, spingerlo al massimo finisce per tradire l'obiettivo vero. È la
**legge di Goodhart** ([sezione su allineamento e
governance](../AIResponsabile/allineamento-e-governance.md)).

Sapere dove si sta giocando è anche il modo migliore per leggere la prossima
notizia che ti capiterà sotto gli occhi: prima di chiederti quanto sia brava la
macchina di cui parla, chiediti se giocava in casa.

## Una nota onesta

Sarebbe disonesto chiudere soltanto con l'entusiasmo. [Questi sistemi hanno
limiti che, con le tecniche di oggi, non spariscono costruendo modelli più
grandi]{.pt-matita}, perché dipendono da come i modelli sono fatti, addestrati
e messi alla prova. Un modello dà per veri fatti che non esistono, e si porta
dietro i pregiudizi dei testi da cui ha imparato. Nessuno dei due difetti è una
sorpresa: entrambi nascono da come il modello viene addestrato e valutato.

`````{tab} Elementare
Un modello linguistico non "sa" le cose: calcola quali parole sono più
probabili dopo quelle precedenti, e ne sceglie una. Funziona perché, nei testi
da cui ha imparato, le parole che seguono sono il più delle volte anche quelle
giuste. Non sempre, però, e per questo a volte il modello inventa con perfetta
sicurezza fatti falsi, che chiamiamo *allucinazioni*. Contribuisce anche il
modo in cui i modelli vengono messi alla prova: molti dei test con cui li si
confronta danno zero punti a chi risponde «non lo so», come a chi sbaglia, e
così premiano chi tira a indovinare. Le allucinazioni si possono ridurre,
facendo cercare al modello le fonti prima di rispondere o insegnandogli a dire
quanto è sicuro, ma nessuno sa ancora come eliminarle del tutto.

Poiché impara da testi scritti da noi, il modello assorbe anche i nostri
pregiudizi: se i dati riflettono discriminazioni, le ripete e a volte le
rafforza, perché puntare sempre sulla risposta più frequente fa sparire le
eccezioni. Non tutti i pregiudizi, però, si correggono allo stesso modo. Se nei
dati ci sono quattro fotografie di qualcuno invece di quattromila, aggiungere
altre fotografie rimette le cose a posto. Se invece i dati ritraggono con
precisione un mondo che tiene quel qualcuno fuori dalla porta, raccoglierne
altri conferma soltanto la situazione attuale, e a cambiare dev'essere la
domanda che facciamo al modello.

Lo stesso succede quando a essere distorta è la risposta considerata giusta, ad
esempio «è stato arrestato» scritto al posto di «ha commesso un reato»: finché
non si trova un altro modo di misurare ciò che interessa, mille esempi in più
ripetono la stessa risposta distorta. Uno strumento potente non è neutrale, e
verificarne le risposte spetta a te.
`````

`````{tab} Superiore
Un modello linguistico è pre-addestrato a massimizzare la verosimiglianza del
testo, non la verità. Ne segue che la fluidità di una frase non ne garantisce
la correttezza, e che la sicurezza con cui una risposta è formulata non è un
indicatore affidabile della sua esattezza. Le allucinazioni formulate con
sicurezza hanno almeno due cause: l'obiettivo del pre-addestramento e una
valutazione che nella maggior parte dei benchmark assegna zero punti a un «non
lo so», premiando così chi risponde a caso {cite}`kalai2025hallucinate`. Si
possono mitigare con il recupero di fonti esterne e con la calibrazione, ma
eliminarle resta un problema aperto ({doc}`sezione su tendenze e
limiti </Transformers/tendenzefuture>`).

I *bias* non sono un bug ma una conseguenza attesa: un modello addestrato su
corpora enormi e non curati ne assorbe la visione dominante, la riproduce e può
amplificarla {cite}`bender2021dangers`. Le cause, però, sono più d'una. In
parte i dati sottorappresentano alcuni gruppi, e allora raccoglierne altri
aiuta. In parte, e il caso è più grave, i dati rappresentano fedelmente un
mondo già iniquo: la regolarità che il modello apprende *è* allora la
disuguaglianza stessa, e nessuna quantità di dati aggiuntivi dello stesso tipo
la corregge, perché il difetto sta in ciò che si chiede al modello di imparare.

La sezione sull’[equità e i bias](../AIResponsabile/equita-e-bias.md) distingue
quattro sorgenti, perché richiedono rimedi diversi, e le sceglie dal catalogo
di Mehrabi e colleghi, che ne elenca molte di più {cite}`mehrabi2021survey`.
Due di queste quattro non si correggono raccogliendo altri dati dello stesso
tipo: sono il bias storico e il bias di misura. In quest'ultimo l'etichetta è un
sostituto distorto della grandezza che interessa, e si corregge soltanto
cambiando la grandezza misurata o modellandone la distorsione
{cite}`fogliato2020fairness`.

A valle restano altre questioni aperte: l'impatto ambientale
dell'addestramento, la concentrazione del potere in pochi attori, gli effetti
sul lavoro e sull'informazione. L'AI Act europeo {cite}`euaiact2024`, in vigore
dall'agosto 2024 ed emendato nel luglio 2026 {cite}`euomnibus2026`, ne affronta
una parte: regola i sistemi in base al rischio del loro uso, e i modelli per
finalità generali anche in base alla loro capacità ({doc}`sezione su
allineamento e governance </AIResponsabile/allineamento-e-governance>`). Per
noi, in ogni caso, il fact-check umano non è opzionale.
`````

Verificare, però, non è possibile a tutti nello stesso modo, e raramente ci si
chiede chi sia nella posizione di accorgersi di un difetto. Dipende da come il
modello viene messo a disposizione, e i modi sono due. Di alcuni modelli si
possono scaricare i **pesi**, cioè i numeri che l’addestramento ha regolato:
sono un file che chiunque può conservare, e quindi chiunque può sondare il
modello, misurarne i difetti, smentire ciò che se ne dichiara. Altri modelli si
raggiungono solo attraverso un'interfaccia, cioè inviando domande al server di
chi li possiede e ricevendo risposte: questi si possono verificare solo con il
permesso del proprietario, e quel permesso può essere revocato. È una questione
di chi può sapere che cosa, non di mercato.

Questa distinzione, inoltre, non corrisponde a una classifica di capacità
({numref}`fig-aperti-chiusi`).

```{figure} ../figures/open-weights-vs-closed.svg
:name: fig-aperti-chiusi
:alt: "Mappa a quadranti. Sull'asse orizzontale come il modello è messo a disposizione: a sinistra i chiusi, raggiungibili solo da un'interfaccia; a destra gli aperti, di cui si scaricano i pesi. Sull'asse verticale la capacità, dal basso verso l'alto. I punti stanno in tutti e quattro i quadranti e nessuno dei due lati domina l'altro: ce ne sono di capaci fra i chiusi e fra gli aperti, e di contenuti in entrambi. I punti non portano nomi."
:width: 88%

Lo schema non contiene dati: ogni punto rappresenta un modello. I due assi sono
indipendenti, perché aperto non vuol dire debole e chiuso non vuol dire
potente, e in tutti e quattro i quadranti c'è qualche modello. I punti sono
senza nome di proposito, perché i nomi cambiano ogni pochi mesi; anche chi stia
davanti sulla frontiera della capacità cambia nel tempo, e va controllato su
una misura che porti una data.
```

## Come continuare a imparare

Questo libro è una mappa, non il territorio. Per proseguire, leggi i paper
originali, cioè gli articoli scientifici in cui ciascuna di queste idee è stata
proposta per la prima volta. Quelli degli ultimi quindici anni si trovano quasi
tutti su arXiv, l'archivio pubblico e gratuito in cui i ricercatori depositano
i propri lavori. I più vecchi no: Weizenbaum, Rosenblatt e Hopfield hanno
pubblicato su riviste, e i loro articoli si cercano sul sito dell'editore o in
biblioteca. I lavori su arXiv, poi, non sono omogenei. Alcuni sono la versione
definitiva di un lavoro che ha già superato una revisione fra pari (il giudizio
di altri ricercatori del campo, che la rivista o il congresso richiede prima di
pubblicare); altri sono *preprint*, che quella revisione non l'hanno ancora
avuta, e dall'esterno i due tipi si distinguono a fatica. Vanno letti come si
leggono le risposte di un modello: senza prendere per buono niente solo perché
è scritto bene.

Soprattutto *riproduci il codice*, perché [un modello si capisce quando lo si
fa girare e lo si rompe]{.pt-matita}. Il metodo, in quattro passi, sta nella
sezione su [come si replica un paper](../PyTorch/replicare-un-paper.md) del
capitolo su PyTorch, e i controlli che contano si fanno senza nemmeno
addestrare il modello.

:::{only} html
Se è la prima volta e un paper ti sembra un altro pianeta, comincia da qui:
apri il notebook di un capitolo con il pulsante "Esegui il codice", cambia un
numero e guarda che cosa si rompe. È lo stesso mestiere, a un decimo della
fatica, e insegna più di una lettura.
:::

:::{only} latex
Se è la prima volta e un paper ti sembra un altro pianeta, comincia da qui:
prendi il codice di un capitolo, mandalo in esecuzione, cambia un numero e
guarda che cosa si rompe. È lo stesso mestiere, a un decimo della fatica, e
insegna più di una lettura.
:::

Tieni a portata di mano i classici: Géron {cite}`geron2025handsmlpytorch` per
la pratica, Chollet e Watson {cite}`chollet2025deep` per l'intuizione (la terza
edizione si legge integralmente online), Goodfellow, Bengio e Courville
{cite}`goodfellow2016deep` per la teoria, e la documentazione di scikit-learn e
PyTorch come compagna quotidiana. Le librerie usate, però, cambiano da un libro
all'altro. Il libro di Géron del 2025 usa scikit-learn e PyTorch, le stesse
librerie di queste pagine; la terza edizione del suo manuale precedente, del
2022 {cite}`geron2022hands`, ancora molto diffusa, quando arriva alle reti
neurali passa a Keras su TensorFlow, un'altra coppia di librerie per le reti.
Chollet e Watson scrivono in Keras 3, che esegue lo stesso codice su motori
diversi, e danno gli esempi anche in PyTorch. Ciò che questi libri insegnano,
comunque, non dipende dalla libreria.

Capitolo per capitolo, la bibliografia contiene poi i manuali di riferimento,
che sui rispettivi argomenti dicono molto più di un testo generale: Sutton e
Barto {cite}`sutton2018reinforcement` per il reinforcement learning, Jurafsky e
Martin {cite}`jurafsky2026speech` per il linguaggio e la voce, Szeliski
{cite}`szeliski2022computer` per la visione, Hamilton {cite}`hamilton2020graph`
per i grafi, Hyndman e Athanasopoulos {cite}`hyndman2021forecasting` per le
serie temporali, Huyen {cite}`huyen2022designing` per la messa in produzione,
Molnar {cite}`molnar2022interpretable` per l'interpretabilità, Barocas, Hardt e
Narayanan {cite}`barocas2023fairness` per l'equità. Diversi di questi manuali
si leggono integralmente e gratuitamente online. Sono quasi tutti in inglese,
come la letteratura di questo campo (quello di Hyndman e Athanasopoulos ha
anche un'edizione italiana online), ed è una delle ragioni per cui questo libro
esiste in italiano.

Poi mettiti alla prova. **Kaggle** è il sito in cui chiunque può misurarsi con
un problema reale, su dati veri, con una classifica e il codice degli altri
partecipanti sotto gli occhi. Partecipare a una competizione è il modo più
rapido per vedere la differenza fra un modello che gira sul tuo computer e un
modello che funziona su dati che non hai scelto tu. Contribuisci anche a un
progetto **open source**, cioè a un programma il cui codice è pubblico e che
chiunque può migliorare. Tieni infine un quaderno degli esperimenti falliti,
perché insegnano più dei successi.

:::{only} html
E torna qui: questa versione del libro si aggiorna, e i capitoli nascono anche
dalle segnalazioni di chi legge. Se un passaggio non ti torna, selezionalo e
mandamelo: i pulsanti che compaiono servono a questo.
:::

:::{only} latex
E torna alla versione online: si aggiorna, e i capitoli nascono anche dalle
segnalazioni di chi legge. Se un passaggio non ti torna, selezionalo lì e
mandamelo: i pulsanti che compaiono servono a questo.
:::

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Tutto il libro poggia su tre idee ricorrenti: i dati (da lì viene quasi tutto
  ciò che un modello sa), le rappresentazioni apprese (le "lenti" che la rete
  si costruisce da sola, dentro una forma che l'esperto disegna ancora a mano)
  e l’ottimizzazione (le manopole del mixer, regolate un poco alla volta).
- Addestrare vuol dire quasi sempre la stessa cosa: misurare quanto il modello
  ha sbagliato e spostare ogni manopola nella direzione che riduce l'errore,
  finché nessun piccolo giro migliora più il risultato. Il punto in cui ci si
  ferma non è necessariamente il migliore, e ciò che conta è come il modello va
  su esempi nuovi. Qualche famiglia arriva al risultato per un'altra strada
  (due reti che si sfidano, oppure imparare agendo invece che da esempi già
  pronti), ma anche lì si tratta di migliorare qualcosa, un passo alla volta.
- Le rette delle leggi di scala non si piegano nel tratto misurato, ma sotto
  c'è un pavimento, una quota di imprevedibilità del linguaggio che nessun
  modello può eliminare, e la sua altezza si può solo stimare. Le "direzioni
  future" invecchiano in fretta: un solo modello, enorme e adattato a mille
  compiti, pochi anni fa era una novità con un nome suo, mentre oggi è la
  normalità.
- I fronti aperti sono quelli in cui costruire modelli più grandi non basta: il
  costo dei testi lunghissimi, la comprensione del *perché* un modello ha
  risposto in un certo modo, la fiducia in un agente che lavora da solo per una
  ventina di passi (se sbaglia un passo su venti, un solo errore rovina tutto e
  gli errori sono indipendenti fra loro, arriva in fondo 36 volte su 100, e non
  è il caso peggiore), e il consumo di energia, acqua e chip, che qualcuno deve
  sostenere.
- Prima di chiederti quanto sia brava una macchina, chiediti se giocava in
  casa: nel mondo digitale tutto è già un numero, provare costa poco e spesso
  il giudizio è contenuto nel materiale. Resta compito nostro rispondere delle
  scelte e decidere quale punteggio far salire.
- Potenza e responsabilità crescono insieme: i fatti inventati con sicurezza e
  i pregiudizi ereditati dai dati dipendono da come i modelli sono fatti,
  addestrati e messi alla prova, e verificare le risposte del modello non è
  opzionale.
- Gli ultimi capitoli non parlano di architetture ma del mestiere: portare un
  modello in produzione, aprirlo per capire, rispondere delle sue conseguenze.
  Da lì dipende se il tuo modello serve o fa danni.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Tutto il libro poggia su tre idee ricorrenti: dati, rappresentazioni apprese
  e ottimizzazione. Una parte del sapere non viene dai dati: il bias induttivo
  dell'architettura (equivarianza alla traslazione della convoluzione, lontano
  dal bordo; equivarianza alla permutazione di una rete su grafo) vale per ogni
  $\theta$, anche a rete non addestrata.
- Per la maggior parte del libro l'apprendimento è la minimizzazione di un
  rischio empirico, $\theta^\star = \arg\min_\theta \mathcal{L}(\theta)$,
  spesso con un termine di regolarizzazione; della discesa stocastica, quando
  l'obiettivo non è convesso, si garantisce al più che si avvicini a un punto
  stazionario, e per le reti sovraparametrizzate la domanda aperta è perché
  generalizzino. Le eccezioni vanno tenute a mente: GAN (gioco minimax),
  reinforcement learning (dati che dipendono dalla politica) e modelli a
  energia (verosimiglianza intrattabile) restano problemi di ottimizzazione, ma
  non sono la minimizzazione diretta di un rischio empirico.
- Le leggi di scala del pre-addestramento non mostrano un ginocchio nel tratto
  misurato, e il pavimento si stima, non si misura ($E \approx 1{,}69$ per
  Hoffmann, $1{,}82$ per Besiroglu, su un corpus e un tokenizzatore precisi).
  Le "direzioni future" invecchiano in fretta: il foundation model è diventato
  così normale che il nome non distingue più niente.
- I fronti aperti sono quelli in cui scalare non basta: il costo
  dell'attenzione sui contesti lunghi (la soglia aritmetica è $n = 6d$, o $12d$
  con la maschera causale, e la memoria della cache stringe prima),
  l'interpretabilità, l'affidabilità degli agenti (con $p$ errore per passo e
  $T$ passi, $(1-p)^T$ è la probabilità di arrivare in fondo se gli errori sono
  indipendenti e tutti fatali; se non sono indipendenti può cadere ovunque in
  $[\max(0,1-Tp);\ 1-p]$) e il consumo energetico con la sua concentrazione
  industriale.
- Buona parte dei successi più visibili è avvenuta in ambienti dove
  osservazioni, costo per prova e giudizio sono già numerici; fuori da lì
  pesano il costo della prova e lo scarto fra simulatore e mondo. È
  un'interpretazione, non un risultato. Restano compiti umani rispondere di una
  scelta e fissare l'obiettivo, che l'ottimizzazione da sola non sa giudicare.
- Potenza e responsabilità crescono insieme: allucinazioni (obiettivo e
  valutazione) e bias (quattro sorgenti, due non correggibili con dati dello
  stesso tipo) dipendono da come i modelli sono fatti, addestrati e valutati, e
  il fact-check umano non è opzionale.
- Gli ultimi capitoli non parlano di architetture ma del mestiere: produzione,
  interpretabilità, responsabilità. Da lì dipende se il tuo modello serve o fa
  danni.
```
`````

## Un ultimo messaggio

Ho scelto di raccontare l'intelligenza artificiale in italiano, su due livelli,
senza mai barare sulla difficoltà. L'ho fatto non perché l'inglese non basti,
ma perché credo che capire una cosa significhi saperla spiegare nella propria
lingua: a un collega, a uno studente, a te stesso alle due di notte davanti a
un errore che non torna.

Se c'è un'eredità che vorrei lasciarti, non è una libreria né un'architettura,
perché quelle invecchiano in fretta. È un modo di stare davanti a questi
strumenti: curiosità senza reverenza, entusiasmo senza fede, e quell'onestà
intellettuale che fa dire "non lo so, verifichiamo" invece di "l'ha detto il
modello". È la differenza fra chi ripete una formula e chi sa come funziona ciò
di cui parla, la stessa che nella {doc}`Prefazione </prefazione>` aveva la
forma di un pappagallo.

Vale ancora ciò che Weizenbaum notava nello stesso paragrafo del 1966 da cui
siamo partiti: quando il funzionamento di un programma viene spiegato in modo
abbastanza chiaro «l'incanto si sgretola», e chi guarda lo sposta «dallo
scaffale marcato *intelligente* a quello riservato alle curiosità». È successo
con ELIZA, il programma che imitava uno psicoterapeuta rimandando a chi gli
scriveva le sue stesse frasi, e succede ancora. È uno dei motivi per cui
l'intelligenza artificiale non si lascia definire: ogni pezzo capito smette di
sembrare intelligenza e diventa «solo» un algoritmo. [Smettere di sembrare
intelligenza, però, non vuol dire smettere di funzionare, e nemmeno di
contare]{.pt-matita}.

Per te queste macchine non sono più una scatola nera: sai di che cosa sono
fatte, cioè di dati, rappresentazioni e ottimizzazione. A restare chiuso non è
più la macchina, ma ciò che ha imparato, e sai anche perché leggerlo sia un
problema aperto. Il resto è pratica.

Buon lavoro, e in bocca al lupo.
