---
titolo_ricerca: "Forecasting neurale: da RNN a Transformer"
descrizione: "Quando il deep learning conviene nelle serie temporali: reti
  ricorrenti, TCN, DeepAR, N-BEATS, Transformer e foundation model, con una TCN
  in PyTorch."
---
# Forecasting neurale: da RNN ai Transformer e ai foundation model

Nella seconda metà degli anni Dieci, in Amazon si poneva un problema di scala
molto grande: prevedere la domanda di *milioni* di prodotti, ciascuno con una
storia di vendite spesso corta, spesso irregolare, a volte fatta di zeri
interrotti da un picco. La soluzione classica sarebbe stata un modello ARIMA
per ogni prodotto. Stimarne milioni, però, è impraticabile, e la maggior parte
di quelle serie è così breve e rumorosa che un modello costruito su una sola di
esse non riuscirebbe a riconoscervi alcuna regolarità. Nel 2017 un gruppo di
ricercatori dell'azienda propose di guardare il problema da un'altra
prospettiva {cite}`salinas2020deepar`: invece di un modello per ogni serie,
addestrare *una sola rete su tutte le serie insieme*, in modo che la previsione
di ciascuna sfrutti le regolarità osservate nelle altre. L'idea di condividere
informazione fra le serie non era nuova, e gli autori citano chi li aveva
preceduti; con quel lavoro, però, l'idea prese la forma che si sarebbe poi
imposta, il modello **globale**, da cui passa lo sviluppo successivo del
forecasting neurale. (L'articolo circolò subito online, ma fu pubblicato su una
rivista scientifica solo tre anni dopo, nel 2020.)

Le sezioni sui {doc}`modelli classici </SerieTemporali/componenti-e-classici>`
e sulla {doc}`validazione </SerieTemporali/validazione-e-feature>` hanno
presentato gli strumenti classici (ARIMA, Holt-Winters) e hanno insistito su un
punto scomodo: quei metodi, nati più di mezzo secolo fa, restano una linea di
base difficilissima da battere. Passiamo ora alle reti neurali. Vedremo in
quali casi convengono, come si sono evolute dalle reti ricorrenti alle
convoluzioni causali fino ai Transformer, e quale direzione hanno preso oggi
con i *foundation model*. Anche qui vale lo stesso avvertimento: passare al
deep learning non migliora automaticamente la previsione.

## Quando conviene il deep learning

Che una rete sia in grado di imparare una serie temporale è fuori discussione;
resta da stabilire in quali casi convenga usarla, e la risposta dipende meno
dall'architettura che dalla forma dei dati. Le famiglie di modelli da
confrontare sono tre: accanto ai modelli classici e alle reti ci sono i modelli
additivi come Prophet, che descrivono la serie come una funzione della data.

`````{tab} Elementare

Un singolo negozio di quartiere ha una storia di vendite corta e irregolare, e
un modello troppo sofisticato non riesce a ricavarne niente di utile. Ha molti
numeri da regolare e pochi giorni su cui regolarli, e finisce per imparare a
memoria anche gli sbalzi capitati per caso, che domani non si ripeteranno. Un
semplice ARIMA prevede altrettanto bene con molta meno fatica. In una catena di
diecimila negozi, invece, molti pattern sono comuni a tutti: il picco del
sabato, il crollo di Ferragosto, l'effetto di una promozione. Una rete neurale
può impararli *una volta sola*, guardando tutti i negozi insieme, e poi
applicarli anche al negozio aperto il mese scorso, che da solo non avrebbe una
storia abbastanza lunga.

Il deep learning conviene quando si presentano alcune di queste quattro
condizioni, e la catena le presenta tutte: **tante serie collegate** fra loro;
relazioni **non lineari**, come una promozione che raddoppia le vendite solo
sotto una certa soglia di prezzo; **fattori esterni** che aiutano a prevedere,
come il meteo, le festività, il prezzo; e il bisogno di una **stima
dell'incertezza** invece di un numero solo. L'incertezza serve perché chi
ordina la merce deve sapere di quanto rischia di sbagliare. [Se invece hai una
sola serie, pulita e lunga, i metodi classici restano spesso la scelta
migliore]{.pt-matita}, e in ogni caso la prima da provare.

C'è poi la terza famiglia. I metodi classici e le reti cercano di scoprire,
ciascuno a modo suo, la regola con cui il valore di un giorno genera quello del
giorno dopo. La terza famiglia sta in mezzo fra le due, e su moltissimi
problemi aziendali basta: invece di cercare quella regola, prende il calendario
e vi disegna sopra una curva, ottenuta come somma di pezzi che si possono
esaminare uno per uno.

Il primo pezzo è una tendenza di fondo a linea spezzata: una retta che ogni
tanto cambia pendenza, come una strada che sale e a un certo punto sale meno. Il
modello sceglie da sé, guardando i dati, i punti in cui la pendenza cambia. Il
secondo pezzo è formato da una o più stagionalità, disegnate con le poche onde
regolari (seno e coseno) introdotte nella sezione sulle feature; possono
essercene due sovrapposte, come la settimana lavorativa e il ciclo
annuale. Il terzo pezzo raccoglie gli effetti delle festività: salti
improvvisi in date che si indicano a mano.

Il programma più usato di questa famiglia si chiama **Prophet**, e lo hanno
descritto in un articolo del 2018 due ricercatori di Facebook, Sean Taylor e
Benjamin Letham {cite}`taylor2018forecasting`. Si è diffuso perché si adatta ai
dati in pochissimo tempo, e perché ciascun pezzo si può mostrare anche a chi
non lavora nel settore.

Rispetto alle altre due famiglie c'è una differenza di fondo, da cui derivano
insieme il pregio e il limite di Prophet: il valore di domani non dipende da
quello di oggi, ma soltanto dalla data. Il modello è una curva adattata ai
punti, e non una catena di giorni legati l'uno all'altro. I buchi nei dati non
gli creano problemi, perché non c'è nessuna catena da interrompere. Per la
stessa ragione, però, su una serie in cui il valore di oggi somiglia molto a
quello di ieri il modello trascura l'informazione più preziosa, quella che un
ARIMA invece usa. I valori anomali, al contrario, lo disturbano: li scambia per
cambi di tendenza, e i suoi autori consigliano di toglierli e di lasciare al
loro posto un buco.

`````

`````{tab} Superiore

Il vantaggio strutturale è il modello globale: un'unica funzione parametrica
$f_\theta$ addestrata sull'intero insieme di $N$ serie
$\{\mathbf{x}^{(i)}_{1:T_i}\}_{i=1}^N$, in luogo di $N$ modelli locali
indipendenti. Poiché $N$ è grande, la stima di $\theta$ dispone di molti più
esempi, e il modello può avere una capacità che una singola serie non
giustificherebbe. Ne segue che cattura i pattern condivisi
(stagionalità tipiche, effetti di calendario) e regolarizza le serie corte con
quelle lunghe.

Le altre tre condizioni che favoriscono una rete sono la non linearità (mappe
che un ARMA lineare non può rappresentare); le covariate esogene $\mathbf{z}_t$
integrate nell'input, $\hat{x}_{t+1} = f_\theta(\mathbf{x}_{1:t},
\mathbf{z}_{1:t+1})$; e l'uscita probabilistica
$p_\theta(\mathbf{x}_{t+1:t+h}\mid \mathbf{x}_{1:t}, \mathbf{z})$ al posto di
una stima puntuale. Si noti che l'articolo di DeepAR usa le lettere in modo
opposto: là $z$ è la serie da prevedere e le covariate si chiamano $x$.

Il modello globale ha però un limite strutturale. [Quando le serie sono poche e
corte, i dati non bastano a controllare la varianza di un modello ad alta
capacità]{.pt-matita}, e i metodi statistici, robusti, parsimoniosi e
interpretabili, restano competitivi, come mostrano le competizioni M raccontate
in {doc}`Il futuro nei numeri </SerieTemporali/overview>`. Il modello globale,
d'altra parte, non è una prerogativa delle reti: può essere globale anche un
insieme di alberi potenziati addestrato su feature ritardate e covariate, che è
il tipo di modello che ha vinto la M5.

Una rete è preferibile all'albero quando servono un'uscita probabilistica per
costruzione, sequenze lunghe con una struttura da imparare, o molti ingressi di
tipo diverso; negli altri casi l'albero globale è la linea di base da battere.

Fra i metodi statistici e le reti si colloca una terza famiglia, che non
descrive come ogni valore dipende dai precedenti e non è nemmeno una rete, e
che su moltissimi problemi aziendali basta: i **modelli additivi
decomponibili**, di cui Prophet {cite}`taylor2018forecasting` è il
rappresentante più diffuso. In questi modelli la serie si scrive come

$$
y(t) = g(t) + s(t) + h(t) + \varepsilon_t ,
$$

dove $g$ è una tendenza lineare a tratti. Questa è la forma di default; ne
esiste anche una con una crescita che satura verso un tetto dichiarato. La
lettera $g$ è quella dell'articolo originale, e non ha niente a che vedere con
la $g_\theta$ che in DeepAR trasforma lo stato della rete nei parametri della
distribuzione. I punti di svolta della tendenza si scelgono in base ai dati fra
molti candidati fissati in anticipo, venticinque per default, distribuiti nel
primo 80% della storia. Sulle variazioni di pendenza si pone un prior di
Laplace, cioè una regolarizzazione L1 che ne annulla la maggior parte; la sua
scala (`changepoint_prior_scale`, $0{,}05$ per default) regola il compromesso
fra una tendenza rigida e una che insegue il rumore.

Quanto agli altri termini, $s$ è una somma di serie di Fourier troncate a $K$
armoniche, con le stesse colonne $\sin(2\pi kt/m)$ e $\cos(2\pi kt/m)$ della
sezione sulle feature; questa forma permette di sovrapporre più periodi e di
regolare la flessibilità attraverso la scelta di $K$. Il termine $h$ raccoglie
gli effetti puntuali su date dichiarate; anche questa è la notazione
dell'articolo, e qui $h(t)$ è una funzione del tempo, non l'orizzonte di
previsione che $h$ indica altrove. Infine $\varepsilon_t$ è il residuo.

Il modello è formulato in termini bayesiani, ma di norma la stima si limita al
massimo a posteriori invece di campionare l'intera distribuzione. Gli
intervalli di previsione, poi, non derivano da una formula chiusa: si ottengono
simulando nel futuro cambi di pendenza con la stessa frequenza e la stessa
ampiezza di quelli osservati nel passato. È un'ipotesi forte, e gli autori la
dichiarano come tale.

Ciò che distingue questa famiglia dalle altre due, più della formula, è che $y$
è una regressione sul tempo e non sui valori passati: non c'è alcuno stato, né
alcuna dipendenza fra $y(t)$ e $y(t-1)$. Il modello è dunque una curva adattata
ai dati, a cui si somma il rumore, e non un processo in cui ogni valore dipende
dai precedenti. Da questa proprietà derivano sia il pregio sia il limite. Il
pregio è che i dati mancanti non compromettono nulla, perché non c'è alcuna
ricorsione da interrompere, e che la stima è veloce. Il limite è che il modello
non sfrutta l'autocorrelazione a breve, da cui dipende la prevedibilità di una
serie molto correlata: su serie di questo tipo un modello che la sfrutta, come
un ARIMA, è avvantaggiato per costruzione. Hyndman e Athanasopoulos, che lo
mettono alla prova su due esempi, osservano che raramente fornisce previsioni
più accurate delle alternative {cite}`hyndman2021forecasting`.

Gli *outlier*, a differenza dei dati mancanti, influiscono sulla stima. La
documentazione della libreria spiega che Prophet li assorbe con cambi di
tendenza, che allargano gli intervalli futuri; che un gruppo di valori estremi
può deformare in modo permanente la stima della stagionalità; e che il rimedio
consiste nel toglierli e nel lasciare al loro posto un buco.

`````

## Reti ricorrenti per il forecasting

Il primo strumento neurale per le sequenze è quello descritto nella
{doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>`: le reti ricorrenti (RNN), che
leggono la sequenza un elemento alla volta e conservano un riassunto di ciò che
hanno letto fino a quel punto. Questo riassunto, lo stato nascosto, costituisce
l'intera memoria della rete. La LSTM di Sepp Hochreiter e Jürgen Schmidhuber
{cite}`hochreiter1997long`, completata da Gers e colleghi con il cancello di
dimenticanza {cite}`gers2000learning`, decide a ogni passo, attraverso i suoi
cancelli, quale parte del riassunto conservare e quale scartare. In quella
sezione il problema era il linguaggio, qui è una serie di numeri. La
ricorrenza resta la stessa; cambiano invece l'ingresso, che a ogni passo è un
numero reale invece di un token, e l'uscita, che è un valore oppure i parametri
di una distribuzione.

`````{tab} Elementare

Con una rete di questo tipo il forecasting si può fare in due modi.

Nel primo modo le dai gli ultimi giorni (mettiamo gli ultimi trenta) e le
chiedi un numero solo, quello di domani. La rete si addestra come qualunque
modello che deve prevedere un numero: in ingresso riceve la finestra di giorni,
e come risposta giusta il valore del giorno dopo. Per prevedere oltre domani si
applica la rete più volte di seguito, fornendole come ingresso le sue stesse
previsioni: è la strategia ricorsiva della {doc}`sezione sulle previsioni a più
passi </SerieTemporali/validazione-e-feature>`, in cui l'errore di ogni passo
si trascina nei passi successivi.

Nel secondo modo una prima rete legge tutta la storia e ne ricava un riassunto,
e una seconda rete, partendo da quel riassunto, scrive la settimana futura un
giorno alla volta, tenendo conto dei giorni che ha già scritto. Un errore sul
lunedì pesa anche qui sul martedì, ma le due reti si addestrano insieme,
sull'errore di tutta la settimana e non su quello del solo giorno dopo. È lo
schema con cui si traduce una frase, una parola alla volta, e proprio da qui è
nata, nel trattamento del linguaggio, l'idea di lasciare che il modello decida
da sé a quali parti del passato dare più peso.

Queste reti hanno però due difetti, che nel forecasting pesano più che altrove.
Il primo è che la loro memoria si consuma: [più il passato è lontano, meno ne
resta nel riassunto, e le LSTM attenuano il problema senza
risolverlo]{.pt-matita}. Il secondo è che si addestrano un passo dopo l'altro,
perché il giorno $t$ non si può calcolare finché non è terminato il calcolo del
giorno $t-1$. Per questo il lavoro si distribuisce male fra le migliaia di
unità di calcolo di una GPU, e l'addestramento è lento.

`````

`````{tab} Superiore

Con una RNN il forecasting assume due forme. Nella forma **seq-to-one** («da
sequenza a uno») la rete legge la finestra dei giorni passati, cioè gli ultimi
$w$ valori $x_{t-w+1}, \dots, x_t$, dove $w$ è la lunghezza scelta per la
finestra, e produce un solo valore, la previsione del passo successivo.
L'addestramento è quello di una regressione, con la finestra come input e
$x_{t+1}$ come bersaglio. Per prevedere più lontano si applica la rete in modo
ricorsivo, reinserendo come input le sue stesse stime, con l'accumulo
dell'errore descritto per la strategia ricorsiva nella {doc}`sezione sulle
previsioni a più passi </SerieTemporali/validazione-e-feature>`.

Nella forma **seq-to-seq**, invece, una prima rete, l’*encoder*, condensa tutta
la storia in pochi numeri, e una seconda rete, il *decoder*, genera a partire
da essi l'orizzonte futuro un passo alla volta, reinserendo a ogni passo il
valore appena prodotto, come in una traduzione si genera la frase d'uscita una
parola alla volta. A differenza della forma precedente, le due reti si
addestrano insieme, con una loss che somma gli errori su tutti i passi
dell'orizzonte e non soltanto sul successivo; l'errore, però, si può accumulare
anche qui. È lo schema da cui, nell'NLP, è nato il meccanismo di attenzione.

I limiti sono però quelli discussi nella {doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>`, e nel forecasting pesano ancora
di più. [La memoria delle RNN semplici si dissolve su orizzonti lunghi, a causa
del gradiente che svanisce, e le LSTM attenuano il problema senza
eliminarlo]{.pt-matita}. L'addestramento è poi sequenziale e poco
parallelizzabile sulle GPU, perché il passo $t$ deve attendere il calcolo del
passo $t-1$.

`````

Questi limiti hanno spinto a cercare architetture capaci di guardare lontano
nel tempo *senza* ricorrenza, e la prima risposta è venuta dalle convoluzioni.

## TCN: convoluzioni che guardano solo indietro

Una convoluzione è l'operazione descritta nella {doc}`sezione sulle reti
convoluzionali </DeepLearning/reti-convoluzionali>`: una piccola finestra che
scorre sui dati e in ogni posizione esegue sempre lo stesso calcolo. Il calcolo
consiste nel prendere i valori che si trovano sotto la finestra, moltiplicarli
per dei pesi e sommarli. Nelle reti convoluzionali la finestra scorreva su
un'immagine; qui scorre su una sequenza di giorni. Rispetto a una rete che
legge un giorno alla volta, il vantaggio è che tutte le posizioni si possono
calcolare contemporaneamente, perché nessuna deve attendere il risultato di
un'altra.

Nel 2018 Shaojie Bai, Zico Kolter e Vladlen Koltun pubblicarono un confronto
sistematico fra reti ricorrenti e reti convoluzionali applicate alle sequenze,
e la conclusione fu sorprendente: su un'ampia gamma di compiti una semplice
rete convoluzionale, opportunamente adattata, eguagliava o superava le LSTM
{cite}`bai2018empirical`. I compiti erano problemi sintetici di memoria, cifre
scritte a mano lette un pixel alla volta, musica polifonica e modelli di
linguaggio. Nessuno di essi era la previsione di una serie reale, e il
risultato va applicato al forecasting tenendo conto di questa riserva. Gli
autori chiamarono la loro rete, riprendendo un nome già in uso presso altri
ricercatori, **Temporal Convolutional Network** (TCN).

Due accorgimenti rendono questa rete adatta a trattare il tempo. Il primo è la
**causalità**: la finestra può prendere il giorno corrente e quelli precedenti,
mai quelli successivi, perché altrimenti la rete userebbe la risposta che deve
prevedere. Il secondo è la **dilatazione**: per coprire un passato lungo senza
impilare centinaia di strati, la finestra di ogni strato non prende giorni
consecutivi ma giorni distanziati, e la distanza raddoppia da uno strato al
successivo. La {numref}`fig-tcn-convoluzioni-causali` mostra i due
accorgimenti insieme.

```{figure} ../figures/tcn-convoluzioni-causali.svg
:name: fig-tcn-convoluzioni-causali
:alt: Schema di una rete convoluzionale temporale con convoluzioni causali dilatate. In basso otto nodi di ingresso disposti lungo l'asse del tempo, dall'istante t meno sette all'istante t. Sopra, tre strati di nodi collegati da archi che saltano sempre all'indietro, verso il passato, con dilatazione crescente uno, due e quattro. Nessun arco punta verso il futuro. Il singolo nodo di uscita in alto a destra, evidenziato in terracotta, riceve informazione da tutti e otto gli ingressi: il campo recettivo, mostrato come cono ombreggiato, è pari a due elevato alla terza, cioè otto istanti.
:width: 100%

Una TCN con convoluzioni causali (nessun arco viene dal futuro) e dilatate (i
salti raddoppiano a ogni strato: 1, 2, 4). Ogni nodo riceve due soli nodi dello
strato inferiore, ma bastano tre strati perché il nodo in cima ne raccolga
$2^3 = 8$. Il tratto di passato che raggiunge un singolo nodo di uscita si
chiama campo recettivo, e cresce in modo esponenziale con la profondità.
```

`````{tab} Elementare

La storia della serie è un diario, con una pagina per ogni giorno. Dieci
strati, ciascuno con un salto doppio rispetto al precedente, bastano a coprire
più di mille pagine, e nessuno di essi legge una pagina non ancora scritta.
Guardare soltanto all'indietro è la causalità. Per coprire molti giorni con
pochi strati servono invece salti sempre più ampi. Diamo ad esempio a ogni
strato una finestra da due giorni, che è la scelta più piccola possibile: il
primo strato guarda ieri e oggi, il secondo salta di due giorni, il terzo di
quattro, il quarto di otto. I salti sommati fanno $1 + 2 + 4 + 8 = 15$ giorni, e
contando anche oggi si arriva a sedici; con dieci strati si superano i mille.
Questa è la dilatazione, e con finestre più larghe di due giorni la copertura
cresce ancora.

[Con quattro strati, però, il sedicesimo giorno indietro manca del tutto, e non
è semplicemente sbiadito]{.pt-matita}: nessuna finestra di ingresso più lunga
può farlo comparire. Per guardare più indietro bisogna aggiungere uno strato,
oppure allargare la finestra di ciascuno.

Impilare dieci strati crea anche un problema, che il calcolo dei giorni non fa
vedere e che compare durante l'addestramento, quando la rete corregge i propri
pesi a partire dall'errore della previsione. Il segnale di errore parte
dall'ultimo strato e risale la pila fino al primo: è la retropropagazione, un
percorso che avviene dentro la rete e non dentro il calendario. Se gli strati
sono molti, lungo il percorso il segnale si attenua fino a sparire.

La rete risolve il problema con un accorgimento nella costruzione degli
strati: uno strato non riscrive il diario da capo, ma conserva accanto a sé la
pagina com'era e vi annota soltanto ciò che ha da aggiungere. Se ogni strato
conserva la pagina di partenza, la correzione trova sempre una scorciatoia per
arrivare fino in fondo, e anche una pila alta di strati resta correggibile.
Tutto questo avviene senza ricorrenza: ogni istante si calcola in parallelo
agli altri, e sulle GPU l'addestramento è rapido, perché non procede un passo
alla volta.

`````

`````{tab} Superiore

Una convoluzione 1-D causale con kernel di dimensione $k$ calcola l'uscita al
tempo $t$ usando soltanto $x_t, x_{t-1}, \dots, x_{t-(k-1)}$. Con un fattore di
dilatazione $d$, i campioni si prendono a distanza $d$ l'uno dall'altro:

$$
y_t = \sum_{i=0}^{k-1} w_i \, x_{t - i\cdot d},
$$

dove $y_t$ è l'uscita dello strato al tempo $t$ (non la serie, che qui resta
$x$), $w_0, \dots, w_{k-1}$ sono i pesi del filtro, condivisi lungo tutta la
sequenza, e $d$ è il passo di dilatazione. Soltanto in questa formula $w$
indica un peso: nel resto della sezione $w$ è la lunghezza della finestra
passata. Impilando $L$ strati con dilatazioni $d_\ell = 2^{\ell}$ per
$\ell = 0, \dots, L-1$, il campo recettivo vale

$$
r = 1 + (k-1)\sum_{\ell=0}^{L-1} 2^{\ell} = 1 + (k-1)\,(2^{L}-1),
$$

cioè cresce in modo esponenziale con la profondità $L$: con $k=2$ e $L=3$ si ha
$r = 8$, come in figura; con $k=3$ e $L=6$ si arriva a $r = 127$ istanti. Si
noti che la formula vale per una convoluzione per livello, che è la forma
adottata nella TCN in PyTorch. L'implementazione originale di Bai e colleghi ne
usa invece due per blocco residuo, e in quel caso il campo recettivo quasi
raddoppia, $1 + 2(k-1)(2^L-1)$, che è il doppio meno uno: il valore $127$
diventa $253$. Chi applica la formula sbagliata a una TCN reale ne sottostima
il campo recettivo di quasi un fattore due.

In pratica ogni blocco aggiunge una connessione residua, come nelle ResNet, che
permette di addestrare pile profonde senza che il gradiente svanisca.
L'aggettivo «residua» ha qui un senso diverso da quello dei residui statistici
dei modelli classici. Non indica «ciò che avanza dopo aver tolto trend e
stagione», ma una scorciatoia che porta l'ingresso oltre il blocco, così che al
blocco resti da imparare soltanto la differenza. A differenza di quanto accade
in una RNN, in addestramento il calcolo è parallelizzabile lungo il tempo: la
profondità sequenziale è quella della pila, $O(L)$, cioè $O(\log r)$ strati per
un campo recettivo $r$ con dilatazioni esponenziali, contro gli $O(n)$ passi di
una ricorrente su una sequenza lunga $n$. In generazione autoregressiva,
invece, anche qui il passo $t$ deve attendere il passo $t-1$.

Anche la TCN ha un punto di rottura, di natura diversa da quello delle RNN:
[una ricorrente attenua progressivamente la memoria lontana, mentre una TCN la
tronca di netto]{.pt-matita}. Per costruzione, nessuna informazione che si
trovi fuori dagli ultimi $r$ istanti raggiunge l'uscita. Di conseguenza
allungare la finestra di ingresso oltre il campo recettivo non serve a nulla, e
per guardare più indietro occorre aggiungere strati o allargare il filtro.

`````

## DeepAR: una rete per mille serie, e una distribuzione

Torniamo al problema di scala affrontato da Amazon. **DeepAR**
{cite}`salinas2020deepar` è la risposta neurale a quel problema, e si fonda su
due idee distinte.

La prima idea è il modello globale, già discusso: una sola rete, addestrata su
tutte le serie insieme, che legge un giorno alla volta e conserva un
riassunto del passato. La rete è una LSTM, quella della {doc}`sezione sui
modelli di sequenza </NaturalLanguageProcessing/modelli-sequenza>`. A ogni
passo riceve due ingressi: il valore del giorno precedente e le informazioni
esterne sul giorno da prevedere, come il calendario, il prezzo o una promozione
già decisa. Sono le variabili esogene della sezione sui modelli classici, che
in questa letteratura prendono il nome di **covariate**.

La seconda idea è più sottile: DeepAR non prevede un *numero*, ma un ventaglio
di valori possibili, ciascuno con la sua probabilità. In statistica un
oggetto di questo tipo si chiama distribuzione.

`````{tab} Elementare

Un bollettino meteorologico serio non dice «domani piove»: dice «70% di
probabilità di pioggia». DeepAR fa lo stesso con le vendite. A ogni passo,
invece di fornire una sola cifra, descrive un ventaglio di futuri plausibili:
il valore più probabile e di quanto il valore vero se ne può discostare. Un
bollettino di questo tipo si giudica dalla probabilità che aveva assegnato
all'esito che poi si è verificato, e l'addestramento della rete consiste tutto
nel rendere questa probabilità la più alta possibile, su tutte le serie
insieme.

Prima di entrare nella rete, ogni serie passa dalla bilancia: la si divide per
la sua media, e alla fine la previsione si moltiplica di nuovo per quella
stessa media. Senza questo passaggio, il prodotto che vende trentamila pezzi al
giorno coprirebbe quello che ne vende tre, e la rete imparerebbe soltanto dal
più grande.

Per prevedere una settimana intera, la rete «tira i dadi» molte volte: genera
centinaia o migliaia di storie possibili, e in ciascuna il valore appena
estratto diventa il punto di partenza dell'estrazione successiva. Alla fine
legge il ventaglio che ne risulta. Il valore centrale, con metà delle storie al
di sotto e metà al di sopra, è la **mediana**, e fa da previsione. Se poi,
giorno per giorno, si scarta il 10% di valori più bassi e il 10% di valori più
alti, quelli che restano formano la **banda di incertezza**, entro cui in
ciascun giorno cadono otto storie su dieci.

Questo modo di procedere, in cui si estrae un valore e si riparte da quello, si
chiama campionamento ancestrale, perché ogni valore estratto è l'antenato di
quelli che vengono dopo.

`````

`````{tab} Superiore

A ogni passo la rete emette i parametri $\boldsymbol{\lambda}_t$ di una
distribuzione $p(x_t \mid \boldsymbol{\lambda}_t)$: per
dati reali una gaussiana, e in tal caso
$\boldsymbol{\lambda}_t=(\mu_t,\sigma_t)$; per conteggi non negativi, come le
vendite, una **binomiale negativa**. Il simbolo $\boldsymbol{\lambda}_t$ è in
grassetto perché ha più di una componente; altrove nel libro la stessa lettera
indica il coefficiente di penalità, che qui non compare. La loss è la
log-verosimiglianza cambiata di segno, sommata su tutte le serie,

$$
\mathcal{L}(\theta) = -\sum_{i=1}^{N} \sum_{t} \log p\big(x^{(i)}_t \mid
\boldsymbol{\lambda}^{(i)}_t\big), \qquad
\boldsymbol{\lambda}^{(i)}_t = g_\theta\big(\mathbf{h}^{(i)}_t\big),
$$

dove $\mathbf{h}^{(i)}_t$ è lo stato nascosto della LSTM per la serie $i$,
$\boldsymbol{\lambda}^{(i)}_t$ sono i parametri di emissione che ne derivano, e
quindi anch'essi propri di quella serie, e $\theta$ sono i parametri
*condivisi* fra tutte le serie. Minimizzare $\mathcal{L}$ equivale a
massimizzare la verosimiglianza dei dati. È la loss descritta in
{doc}`Da dove viene la loss </RetiNeurali/da-dove-viene-la-loss>`, applicata
separatamente a ciascun passo temporale.

Fra addestramento e inferenza c'è un'asimmetria che la formula non mostra: in
addestramento lo stato $\mathbf{h}_t$ si calcola a partire dal valore osservato
al passo precedente, in inferenza a partire dal valore appena campionato. È il
*teacher forcing* della {doc}`sezione sul seq2seq
</NaturalLanguageProcessing/seq2seq-traduzione>`, e il disallineamento fra le
due fasi rimane. Gli autori dichiarano tuttavia di non averne osservato effetti
negativi nel forecasting, a differenza di quanto è stato osservato per il
linguaggio, e di aver provato varianti dello *scheduled sampling* senza
ottenere guadagni di accuratezza e con una convergenza più lenta.

Un modello globale deve inoltre rendere confrontabili serie di scala molto
diversa. Prima di entrare nella rete, ogni serie si divide per una propria
scala $\nu_i$: nel lavoro citato è uno più la media dei suoi valori nella
finestra di condizionamento, una scelta che gli autori stessi definiscono
euristica. I parametri della distribuzione in uscita si riportano poi alla
scala di partenza, ciascuno secondo la propria regola: la media si moltiplica
per $\nu_i$, la dispersione della binomiale negativa si divide per
$\sqrt{\nu_i}$. Senza questa normalizzazione, una serie da trentamila unità e
una da tre non possono stare nella stessa rete, perché la seconda scompare nel
gradiente della prima.

Alla normalizzazione si affianca un secondo accorgimento, altrettanto
importante: la scala rende confrontabili le ampiezze, mentre il campionamento
stabilisce quante volte la rete esamina ciascuna serie. Le finestre di
addestramento si estraggono con probabilità proporzionale alla scala della
serie, e non in modo uniforme, perché le serie grandi sono poche e, con
un'estrazione uniforme, la rete le vedrebbe troppo di rado.

La previsione su più passi avviene per campionamento ancestrale. Si lavora su
una serie alla volta, e d'ora in poi l'indice $i$ resta sottinteso. Si estrae
$\hat{x}_{t+1}\sim p(\cdot\mid \boldsymbol{\lambda}_{t+1})$, lo si reinserisce
come input per calcolare lo stato successivo, $\mathbf{h}_{t+2} =
\text{LSTM}(\mathbf{h}_{t+1}, \hat{x}_{t+1}, \mathbf{z}_{t+2})$, e da questo si
ricavano i parametri del passo seguente; si ripete il procedimento fino
all'orizzonte. Molte traiettorie ottenute in questo modo forniscono, per ogni
passo, i quantili della previsione. Per gli intervalli non c'è dunque una
formula chiusa: si ottengono con il metodo Monte Carlo.

`````

Il campionamento ancestrale è il meccanismo con cui si costruisce la
previsione, e lo si può osservare su un modello giocattolo di venti righe. A
ogni passo la rete vera calcola due numeri: il valore attorno a cui si aspetta
il giorno successivo, e di quanto quel giorno può discostarsene. Nel modello
giocattolo nessuno impara questi due numeri: li stabiliamo noi, con la regola
più semplice a disposizione, la stessa AR(1) della sezione sui modelli classici
(il 60% del valore di ieri, più quattro). Qui interessa infatti soltanto il
meccanismo: campionare, reinserire il campione, ripetere.

```python
import numpy as np

rng = np.random.default_rng(0)

# A ogni passo il "modello" predice media e deviazione del prossimo valore.
def prossimo(x_prec):
    mu = 4.0 + 0.6 * x_prec     # parte deterministica (media condizionata)
    sigma = 1.0                 # incertezza a un passo
    return mu, sigma

# Previsione probabilistica a 5 passi per CAMPIONAMENTO ANCESTRALE:
# molte traiettorie, ciascuna reinietta il proprio campione come input.
orizzonte, n_traj = 5, 20000
x_T = 12.0
traj = np.zeros((n_traj, orizzonte))
for j in range(n_traj):
    x = x_T
    for h in range(orizzonte):
        mu, sigma = prossimo(x)
        x = rng.normal(mu, sigma)   # si CAMPIONA, non si prende la media
        traj[j, h] = x

# Dai campioni ricaviamo i quantili: la banda di previsione.
q10, q50, q90 = np.percentile(traj, [10, 50, 90], axis=0)
for h in range(orizzonte):
    print(f"t+{h+1}:  mediana {q50[h]:5.2f}   banda 80% [{q10[h]:5.2f}, {q90[h]:5.2f}]"
          f"   larga {q90[h] - q10[h]:.3f}")
```

```text
t+1:  mediana 11.20   banda 80% [ 9.91, 12.47]   larga 2.556
t+2:  mediana 10.73   banda 80% [ 9.22, 12.22]   larga 3.008
t+3:  mediana 10.42   banda 80% [ 8.87, 12.02]   larga 3.149
t+4:  mediana 10.25   banda 80% [ 8.68, 11.83]   larga 3.159
t+5:  mediana 10.15   banda 80% [ 8.58, 11.74]   larga 3.166
```

Il programma stampa cinque righe, una per ogni giorno previsto, con la mediana
delle ventimila storie generate e i due estremi della banda.

La mediana rientra verso la media di lungo periodo, la stessa della sezione sui
modelli classici, cioè il valore che la regola lascia invariato,
$\mu = 4/(1-0{,}6) = 10$. Nello stesso tempo la banda si allarga: la distanza
fra i suoi due estremi, stampata nell'ultima colonna, passa da $2{,}56$ a
$3{,}01$ e poi a $3{,}15$.

Dal terzo giorno in poi, però, la crescita quasi si arresta: $3{,}149$,
$3{,}159$, $3{,}166$. La banda vera cresce ancora di qualche centesimo, ma a
questa scala ventimila storie non bastano più a distinguere l'allargamento
dalle fluttuazioni dovute al campionamento. Il programma stampa la larghezza in
una colonna a parte per questa ragione: se la si ricavasse dagli estremi
arrotondati al centesimo, fra il terzo e il quarto giorno sembrerebbe non
crescere affatto. In questo esempio
il limite vale $3{,}20$, e al quinto giorno la banda vera ne ha già raggiunto
il $99{,}7\%$.[^banda-limite] Disegnata su dieci giorni
({numref}`fig-ventaglio-che-si-assesta`), questa crescita che rallenta fino
quasi ad arrestarsi determina la forma dell'intero ventaglio.

```{figure} ../figures/ventaglio-che-si-assesta.svg
:name: fig-ventaglio-che-si-assesta
:alt: "Due grafici affiancati. A sinistra, il ventaglio di previsione: in ascissa i giorni previsti in avanti, da oggi a dieci, in ordinata il valore. Dall'ultimo giorno osservato, un punto in alto a sinistra, parte una linea terracotta, la mediana, che scende e si appiattisce sulla riga ocra della media di lungo periodo, che vale dieci; attorno a essa si apre una banda teal. A destra, la larghezza di quella stessa banda contro l'orizzonte: parte da 2,563 al primo giorno, sale a 3,128 al terzo e arriva a 3,2038 al decimo, dove la riga tratteggiata del tetto, 3,2039, le resta appena sopra: a questa scala le due linee non si distinguono. Quasi tutto l'allargamento sta nei primi tre giorni."
:width: 100%

Il ventaglio a sinistra e la sua larghezza a destra, per la stessa regola AR(1)
del programma, con la banda calcolata invece che campionata: per questo i
valori differiscono, di qualche centesimo al massimo, da quelli stampati dal
programma. La mediana rientra verso la media di lungo periodo e la banda si
allarga, ma non all'infinito: quasi tutto l'allargamento avviene nei primi tre
giorni, poi la larghezza si avvicina dal basso a un limite che non supera.
```

Questo assestamento è l'altra faccia del rientro verso la media visto con i
modelli classici. Una serie che torna sempre verso il proprio valore centrale
non può diventare imprevedibile senza limite, e la sua banda si stabilizza su
quella di lungo periodo.

Per le serie prive di un valore centrale, come una passeggiata aleatoria,
l'incertezza continua invece a crescere senza fermarsi. Al modello giocattolo
manca poi l'incertezza sul modello stesso, perché la regola con cui prevediamo
coincide per ipotesi con quella che genera la serie: l'abbiamo scritta noi in
entrambi i ruoli. Su una serie reale nessuno conosce questa regola: va stimata
dai dati, e la stima può risultare sbagliata.

La regola del modello giocattolo è tanto semplice che i cinque
intervalli si potrebbero calcolare anche con carta e penna, senza generare
alcuna storia. I due calcoli coincidono a meno di tre centesimi: lo scarto più
grande, al quinto giorno, è fra $3{,}166$ e $3{,}194$. La differenza che resta
è dovuta alle fluttuazioni del campionamento, e non a un difetto del metodo.

Il procedimento che genera molte storie a caso e ne legge il ventaglio si
chiama metodo Monte Carlo, dal nome del casinò. Nella rete vera è l'unica
strada praticabile: il calcolo passa attraverso una LSTM, e per gli intervalli
non esiste una formula chiusa. [In ogni caso il ventaglio è l'informazione che
una previsione probabilistica dichiara e che una previsione puntuale
nasconde]{.pt-matita}.

## N-BEATS: solo percettroni, ma interpretabili

Nel 2019 Boris Oreshkin e colleghi mostrarono che per battere i metodi
statistici non servivano né la ricorrenza né le convoluzioni. Bastavano gli
strati più comuni, quelli in cui ogni neurone riceve le uscite di tutti i
neuroni dello strato precedente (i percettroni della {doc}`sezione sul
percettrone </RetiNeurali/percettrone>`), disposti secondo l'architettura
giusta {cite}`oreshkin2020nbeats`.[^date-nbeats] **N-BEATS** (*Neural Basis
Expansion Analysis for Time Series*) è composto soltanto da strati di questo
tipo, e la sua idea più elegante è il **doppio residuo**.

`````{tab} Elementare

Una serie si spiega a strati, come si pela una cipolla. Il primo blocco guarda
la finestra passata e produce due cose: una ricostruzione di ciò che ha capito
del passato, il *backcast*, e una parte della previsione del futuro, il
*forecast*. A questo punto si *sottrae* la ricostruzione dal passato: [ciò che
resta è la parte che il primo blocco non ha saputo spiegare, e passa al
secondo blocco]{.pt-matita}, che ripete la stessa operazione su quel residuo.
Blocco dopo blocco, ciascuno spiega una parte in più della serie, e le
previsioni parziali si sommano per formare quella finale.

Il risultato più interessante si ottiene quando ad alcuni blocchi si impone un
vincolo. A un blocco si permette di disegnare soltanto curve dolci, e quel
blocco finisce per occuparsi della tendenza di fondo; a un altro si permettono
soltanto onde che si ripetono, e quello si occupa dei cicli.
In questo modo la rete non si limita a prevedere, ma mostra anche quanta parte
della previsione è tendenza e quanta è ciclo, cosa rara per una rete neurale.

`````

`````{tab} Superiore

Ogni blocco $b$ riceve un residuo $\mathbf{x}^{(b)}$ e, attraverso una pila di
strati densi seguita da una proiezione su una base, produce due uscite: un
**backcast** $\hat{\mathbf{x}}^{(b)}$ (la parte dell'ingresso che il
blocco sa spiegare) e un **forecast** $\hat{\mathbf{y}}^{(b)}$ (il suo
contributo alla previsione). Il doppio residuo combina le due uscite così:

$$
\mathbf{x}^{(b+1)} = \mathbf{x}^{(b)} - \hat{\mathbf{x}}^{(b)}, \qquad
\hat{\mathbf{y}} = \sum_{b} \hat{\mathbf{y}}^{(b)},
$$

dove [l'ingresso del blocco successivo è ciò che il blocco corrente non ha
saputo spiegare]{.pt-matita}, e la previsione finale è la somma dei contributi
di tutti i blocchi. Nella variante *interpretabile* la base è vincolata, con
polinomi di grado basso per il trend e termini di Fourier per la stagionalità,
in modo che i blocchi, raccolti in due gruppi, restituiscano ciascuno una
componente leggibile. Nella variante *generica* la base è invece appresa
liberamente, e la rete non contiene alcuna componente statistica innestata, ma
soltanto strati densi.

Nel gruppo della tendenza il forecast di un blocco è
$\hat{\mathbf{y}}^{(b)} = \mathbf{T}\,\mathbf{c}^{(b)}$, con
$\mathbf{T} = [\mathbf{1}, \mathbf{t}, \dots, \mathbf{t}^p]$,
$\mathbf{t} = (0, 1, \dots, h-1)^\top / h$ e $p$ piccolo (gli autori usano 2).
Nel gruppo della stagionalità $\mathbf{T}$ è sostituita dalla matrice dei
$\cos(2\pi i\,\mathbf{t})$ e dei $\sin(2\pi i\,\mathbf{t})$, per $i$ fino a
$\lfloor h/2 \rfloor - 1$. La pila densa del blocco predice i coefficienti
$\mathbf{c}^{(b)}$, e lo stesso vale per il backcast, con la base calcolata
sulla finestra passata. Il gruppo della tendenza precede quello della
stagionalità, così che la finestra, quando raggiunge i blocchi della
stagionalità, è già privata della tendenza.

Il risultato sulla M4 va letto tenendo conto del protocollo. Gli autori
ottengono un miglioramento di circa l’11% rispetto al riferimento statistico e
del 3% rispetto al vincitore della gara, ma con un insieme di 180 reti.
L'insieme combina tre funzioni di perdita (sMAPE, MASE e MAPE), sei lunghezze
della finestra passata, da due a sette volte l'orizzonte, e diverse
inizializzazioni casuali; le previsioni delle reti si aggregano con la
mediana. In appendice mostrano che già con 18 reti il risultato resta il
migliore della M4 {cite}`oreshkin2020nbeats`. La valutazione è successiva alla
gara e ne usa i dati: N-BEATS non vi ha partecipato.

`````

La parola «residuo» assume qui un terzo significato, affine ai primi due. Nella
decomposizione indicava la parte imprevista che restava dopo aver tolto trend e
stagione; per un modello stimato indicava l'errore che restava dopo la stima;
qui indica ciò che resta dopo un blocco della rete, e che passa al blocco
successivo. Ogni volta è «ciò che non è stato spiegato», e cambia soltanto chi
ha provato a spiegarlo. A questa famiglia non appartiene invece la
*connessione residua* delle TCN, che somma l'ingresso di un blocco alla sua
uscita: lì non resta nulla di non spiegato, e l'ingresso viene soltanto
portato oltre il blocco.

La variante in cui alcuni blocchi si occupano della tendenza e altri della
stagionalità si chiama interpretabile, e collega il forecasting neurale alla
decomposizione della sezione sui modelli classici, riavvicinandolo ai modelli
statistici. N-BEATS mostrò anche che per battere i metodi statistici non era
necessario innestare parti di statistica dentro la rete, come faceva l'ibrido
ES-RNN di Smyl, vincitore della M4. Gli autori scrivono che sui dati della
M4, contrariamente all'opinione diffusa all'epoca, i componenti di base del
deep learning bastavano da soli {cite}`oreshkin2020nbeats`.

## Transformer per le serie, e un modello lineare che li batte

Nel trattamento del linguaggio il {doc}`meccanismo di attenzione
</Transformers/attenzione>`, che considera insieme tutti gli elementi di una
sequenza e assegna a ciascuno un peso secondo la sua importanza, ha preso il
posto delle reti che leggevano la sequenza in ordine
{cite}`vaswani2017attention`. Applicarlo alle serie temporali era una scelta
naturale: un Transformer mette in comunicazione due giorni molto lontani con
un solo passaggio, mentre una rete ricorrente deve trasportare l'informazione
attraverso tutti i giorni intermedi, e l’attenua tanto più quanto più i due
giorni sono lontani.

Ne sono nate molte architetture dedicate. Le due più note partono dallo stesso
ostacolo e lo affrontano in modi diversi. L'ostacolo è il costo di calcolo:
confrontare ogni giorno con ogni altro giorno richiede, su una finestra di
mille giorni, un milione di confronti, e il numero cresce con il quadrato della
lunghezza. **Informer** {cite}`zhou2021informer` calcola soltanto una parte dei
confronti, scelta con cura, invece di calcolarli tutti. **Autoformer**
{cite}`wu2021autoformer` pone una domanda diversa: invece di confrontare coppie
di giorni, cerca le somiglianze della serie con sé stessa spostata all'indietro
nel tempo, cioè l’autocorrelazione, da cui prende il nome. Per calcolarle tutte
rapidamente usa la trasformata di Fourier, la stessa con cui la {doc}`sezione
dal suono alle feature </Audio/dal-suono-alle-feature>` scomponeva un accordo
nelle sue note, parente stretta della serie di Fourier da cui vengono il seno e
il coseno dei termini stagionali. Fra un blocco e l'altro, poi, scompone la
serie in tendenza e stagionalità.

Nel 2022, però, un confronto con dei modelli lineari ridimensionò quei
risultati.

`````{tab} Elementare

Un gruppo di ricercatori pose una domanda scomoda già nel titolo dell'articolo:
«I Transformer sono efficaci per prevedere le serie temporali?». Sui banchi di
prova più usati la risposta fu inattesa: modelli lineari semplicissimi, poco
più di una retta tracciata sui dati, battevano quei Transformer sofisticati. I
ricercatori ne provarono più d'uno. Il più semplice è una sola retta; un
altro, che chiamarono **DLinear**, separa prima la serie in tendenza e
stagionalità e poi traccia una retta su ciascuna delle due.

Fecero poi due prove che contano più della classifica. Nella prima, con la
retta più semplice, mescolarono l'ingresso: presero i giorni passati da fornire
al modello e li rimisero in ordine sparso. Un modello che sfrutta l'ordine del
tempo, in queste condizioni, dovrebbe peggiorare di molto. Sui cambi fra valute
i Transformer non si accorsero del mescolamento, mentre la retta peggiorò di
più di un quarto: su quella serie era la retta a usare l'ordine del tempo. Su
un'altra serie, invece, il mescolamento danneggiò quasi tutti i modelli. Quanto
un modello usi l'ordine del tempo non è dunque una sua proprietà fissa: lo si
scopre misurandolo, un banco di prova alla volta.

Nella seconda prova, questa volta con tutta la famiglia dei modelli lineari,
allungarono il tratto di passato fornito al modello. Un modello che sa
ricavare informazioni da una storia lunga dovrebbe prevedere meglio quando ne
riceve di più. I Transformer, con la finestra più lunga, restavano invece allo
stesso livello o peggioravano, mentre i modelli lineari miglioravano quasi
dappertutto.

Da queste prove non si conclude che i Transformer siano inutili, ma che un
modello più complesso non è per questo migliore. [Prima di celebrare un modello
elaborato bisogna confrontarlo con la linea di base più semplice a cui riesci a
pensare]{.pt-matita}, e controllare che usi davvero l'informazione che dichiara
di usare.

Un Transformer progettato appositamente, come il Temporal Fusion Transformer,
resta invece utile quando le informazioni esterne sono molte e di tipi diversi:
quelle che non cambiano mai, come la città del negozio; quelle già scritte nel
calendario anche per i giorni da prevedere, come le feste; quelle che si
conoscono soltanto per i giorni già passati, come il meteo misurato. È utile
anche quando si vuole sapere su che cosa il modello si è basato, perché indica,
previsione per previsione, a quali informazioni e a quali giorni ha dato più
peso, mentre un modello lineare ha pesi sempre uguali. Questa indicazione,
però, è soltanto un indizio di dove il modello ha guardato, e non la prova di
che cosa ha usato per decidere.

`````

`````{tab} Superiore

Il costo quadratico $O(n^2)$ dell'attenzione piena sulle sequenze lunghe aveva
motivato numerose architetture dedicate (Informer {cite}`zhou2021informer`,
Autoformer {cite}`wu2021autoformer`, FEDformer {cite}`zhou2022fedformer`), che
hanno tutte un costo inferiore al quadratico, anche se le ultime due dichiarano
di perseguire l'accuratezza prima dell'efficienza. Zeng e colleghi
{cite}`zeng2023transformers` proposero come termine di confronto una famiglia
di modelli lineari, che chiamarono LTSF-Linear. Il modello più semplice della
famiglia è una singola mappa $\hat{\mathbf{x}}_{t+1:t+h} =
\mathbf{W}\,\mathbf{x}_{t-w+1:t}$, dove $w$ è la lunghezza della finestra
passata, $h$ l'orizzonte e $\mathbf{W}$ la matrice appresa; la variante DLinear
decompone prima la serie in trend e stagionalità, e applica una mappa a
ciascuna componente. Su nove dataset di forecasting a lungo orizzonte questa
famiglia eguaglia o supera i Transformer dedicati.

Il protocollo, descritto in appendice, cambia la lettura del confronto: nella
tabella principale i modelli lineari ricevono una finestra passata di $336$
istanti, i Transformer di $96$. Gli autori giustificano questa differenza con
la prova sulla lunghezza della finestra passata, e i lavori successivi hanno
ripreso la stessa scelta, dichiarandola.

Preso da solo, il verdetto sarebbe una classifica, e le classifiche
invecchiano. Non invecchiano invece le due prove con cui gli autori lo
spiegano. I numeri della prima si riferiscono al modello lineare semplice; la
seconda riguarda tutta la famiglia.

*La prima è il mescolamento dell'ingresso.* Se un modello usa l'ordine
temporale, permutare a caso le posizioni della finestra passata deve
peggiorarne le prestazioni. Sui tassi di cambio le prestazioni dei metodi
basati su Transformer restano praticamente invariate: lo scostamento medio
dell'errore quadratico (MSE) è dell'ordine di un decimo di punto percentuale, e
per due dei tre è perfino un miglioramento. Lo stesso trattamento fa invece
salire in media del 27% l'MSE del modello lineare: su quei dati è la retta a
usare l'ordine temporale.

Su ETTh1 il quadro è diverso. Il dataset raccoglie la temperatura dell'olio di
un trasformatore elettrico (la macchina di una cabina elettrica, non
l'architettura) e sei misure di carico. Con il mescolamento peggiorano anche i
due Transformer che introducono nel modello un *bias induttivo* proprio delle
serie temporali: FEDformer del 73% e Autoformer del 57% (il modello lineare
dell’81%). Informer, privo di questo bias, invece no: si ferma al 2%. Se ne
ricava che, se un modello non peggiora quando gli si distrugge l'ordine
dell'ingresso, su quei dati non stava usando l'ordine, qualunque sia il suo
punteggio; e che un Transformer può imparare a usarlo, se l'architettura lo
induce a farlo.

*La seconda è la lunghezza della finestra passata.* Un modello che estrae
relazioni temporali da una storia lunga deve migliorare quando ne riceve una
porzione più ampia. I Transformer, quando la finestra si allunga, restano
invariati o peggiorano; i modelli lineari migliorano sulla maggior parte di
quei dataset, ma non su tutti: sui tassi di cambio, riferiscono gli autori, la
finestra lunga non aiuta nemmeno loro. Considerate insieme, [le due prove
indicano che su quei banchi di prova l'attenzione non sempre estraeva le
relazioni temporali che dichiarava di estrarre]{.pt-matita}. Gli autori
attribuiscono il fenomeno al fatto che l'attenzione, da sola, è equivariante
alle permutazioni, cioè non distingue l'ordine dei suoi ingressi, e al
sovradattamento al rumore, e ne concludono che l'efficacia dei Transformer su
questo compito va messa in discussione.

Questo risultato non condanna i Transformer in generale. Il **Temporal Fusion
Transformer** di Lim e colleghi {cite}`lim2021temporal` resta competitivo
quando servono covariate multiple (statiche, note nel futuro, osservate solo
nel passato) e interpretabilità. Le covariate statiche passano attraverso
codificatori che condizionano tutto il resto della rete. Reti di selezione
delle variabili, costruite su blocchi residui con un *gating* che può
disattivare i rami inutili, pesano gli ingressi a ogni passo. Un
codificatore-decodificatore LSTM elabora il contesto vicino, e un'attenzione
multi-testa interpretabile quello lontano. L'uscita, infine, è un insieme di
quantili, addestrati con la pinball loss della sezione sulla validazione,
sommata sui livelli $\tau$: il modello quindi, a differenza di DeepAR, non
assume una famiglia di distribuzioni.

L'interpretabilità deriva dalla selezione delle variabili, dalla scomposizione
dell'importanza per tipo di ingresso e da pesi di attenzione ispezionabili.
Sull'ultimo punto vale la cautela espressa nella {doc}`sezione su attribuzione
e meccanicistica </Interpretabilita/attribuzione-e-meccanicistica>`: i pesi di
attenzione sono un indizio suggestivo, non una spiegazione affidabile
{cite}`jain2019attention`, mentre le prime due fonti di interpretabilità
restano valide anche senza quei pesi.

La classifica, del resto, è già cambiata. Nie e colleghi hanno risposto a Zeng
sugli stessi banchi di prova e con la stessa finestra lunga. **PatchTST**
divide la finestra passata in segmenti di $16$ istanti con passo $8$, e usa
ciascun segmento come un token, alla maniera dei *patch* di un Vision
Transformer; tratta poi ogni variabile come una serie a sé, con pesi condivisi
(*channel independence*). Con token che contengono già una forma locale, e con
una sequenza di token circa otto volte più corta, l'attenzione torna a trarre
vantaggio dalla finestra lunga, e il modello supera DLinear sulla maggior parte
di quei dataset {cite}`nie2023time`. Le due prove di Zeng restano valide come
metodo. Secondo Nie e colleghi, però, quelle prove colpivano insieme due scelte
di progetto: un istante per token, e tutte le variabili mescolate nello stesso
token. L'ablazione mostra che contano tutti e due i rimedi, i segmenti e il
trattamento indipendente delle variabili.

`````

## Foundation model per le serie temporali

I *foundation model* per le serie temporali riprendono l'idea dei grandi
modelli linguistici: si pre-addestra un modello su una collezione molto vasta
di serie, e poi lo si usa per prevedere serie mai viste, senza addestrarlo di
nuovo. Questo uso prende il nome di forecasting *zero-shot*. I primi modelli di
questo tipo sono comparsi a partire dal 2023, e rispetto a un modello
linguistico sono piccoli: hanno per lo più da pochi milioni a qualche centinaio
di milioni di parametri, con rare eccezioni oltre il miliardo.

`````{tab} Elementare

Un modello linguistico impara la lingua leggendo miliardi di frasi, e poi sa
scrivere su argomenti nuovi. Allo stesso modo un *foundation model* per le
serie impara la «grammatica» dei fenomeni temporali (tendenze, cicli, picchi)
leggendo milioni di serie di ogni tipo. Poi gli dai una serie che non ha mai
incontrato, per esempio le vendite del tuo negozio, e il modello ne prevede il
seguito senza essere addestrato da capo.

Il modello Chronos, di Amazon, trasforma i numeri in parole. Si sceglie un
vocabolario di qualche migliaio di simboli e si stabilisce che ciascun simbolo
copre un piccolo intervallo di valori; così «$23{,}7$ gradi» diventa,
supponiamo, il simbolo numero $1372$. [A quel punto una serie è una frase, e
prevedere il seguito vuol dire completare la frase]{.pt-matita}, che è il
compito per cui i modelli linguistici sono già costruiti. Dato che una frase si
può completare in molti modi, il modello scrive molti seguiti diversi e legge
il ventaglio che ne risulta: anche qui la previsione arriva con la sua
incertezza.

Quello dei foundation model è un campo promettente ma giovane: questi modelli
non battono sempre i metodi costruiti su misura, né i vecchi metodi classici.
Quando li si mette alla prova su una serie, resta inoltre il sospetto che
quella serie fosse già fra i milioni di serie lette durante l'addestramento, e
in quel caso il modello non sta prevedendo una serie mai vista, ma una che
conosce già.

`````

`````{tab} Superiore

**Chronos** {cite}`ansari2024chronos` (Amazon, 2024) scala e quantizza i valori
reali in un vocabolario finito di *token*, poi addestra un modello linguistico
della famiglia T5, da 20 a 710 milioni di parametri, con la consueta
*cross-entropy* sul token successivo, su un ampio corpus di serie reali e
sintetiche. In inferenza campiona traiettorie di token e le riconverte in
valori, ottenendo una previsione probabilistica senza bisogno di architetture
ad hoc. Un'alternativa è **TimesFM** di Google {cite}`das2024timesfm` (2023),
un modello *decoder-only* da 200 milioni di parametri che opera su *patch* di
istanti, pre-addestrato su un corpus dell'ordine di cento miliardi di punti
temporali.

Entrambi dichiarano prestazioni *zero-shot* competitive con quelle di modelli
addestrati sul singolo compito, ma il protocollo di valutazione è determinante.
Dei 42 dataset su cui si misura Chronos, 15 fanno parte anche del suo insieme
di addestramento, e su di essi il confronto è in dominio; lo *zero-shot* vale
per gli altri 27, tenuti fuori dall'addestramento. Di qui la cautela: il campo
ha pochi anni, [i confronti dipendono da quali serie il modello ha già visto e
da quale banco di prova si usa]{.pt-matita}, e su serie corte o molto
specifiche i metodi classici restano spesso preferibili.

`````

## In pratica: una TCN in PyTorch

Traduciamo in codice la TCN della {numref}`fig-tcn-convoluzioni-causali`.
L'elemento centrale è la convoluzione causale, e per ottenerla serve un piccolo
accorgimento, lo stesso usato nell'implementazione originale.

Quando una finestra che scorre su una sequenza di numeri si trova sul primo
giorno, alla sua sinistra non c'è niente: mancano dei valori, e la libreria li
sostituisce con degli zeri. Li aggiunge però da entrambe le parti, anche a
destra, dove il tempo non è ancora arrivato, e così il risultato è più lungo
dell'ingresso. [La soluzione è chiedere comunque gli zeri e poi eliminare la
coda a destra]{.pt-matita}. Il risultato è lo stesso che si avrebbe aggiungendo
gli zeri soltanto a sinistra: la sequenza ha la lunghezza di partenza, e
l'uscita del giorno $t$ non ha mai attinto a valori del futuro.

Il numero di zeri da chiedere è $(k-1)\,d$, dove $k$ è l'ampiezza della
finestra (il numero di valori che prende) e $d$ è il salto che li
distanzia: con una finestra da tre valori distanziati di due, per esempio, ne
servono quattro.

```python
import torch
import torch.nn as nn

class Taglia(nn.Module):
    """Rimuove gli ultimi `n` istanti: preserva la causalità."""
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):                 # x: (batch, canali, tempo)
        return x[:, :, :-self.n].contiguous() if self.n > 0 else x

class BloccoTCN(nn.Module):
    def __init__(self, c_in, c_out, kernel=3, dilation=1):
        super().__init__()
        pad = (kernel - 1) * dilation      # padding causale (a sinistra nel tempo)
        self.conv = nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation)
        self.taglia = Taglia(pad)          # elimina il padding di troppo a destra
        self.relu = nn.ReLU()
        # connessione residua: adatta i canali con una conv 1x1 se necessario
        self.giu = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def forward(self, x):
        y = self.relu(self.taglia(self.conv(x)))   # uscita causale, stessa lunghezza
        r = x if self.giu is None else self.giu(x)
        return self.relu(y + r)

class TCN(nn.Module):
    # nel disegno le finestre erano da 2 valori e tre strati arrivavano a 8
    # istanti; qui sono da 3, e con tre strati il campo recettivo diventa 15
    # (in generale 1+(k-1)(2^L-1)): passare finestre più lunghe è sprecato
    def __init__(self, c_in=1, canali=32, kernel=3, n_blocchi=3):
        super().__init__()
        strati = []
        for i in range(n_blocchi):
            d = 2 ** i                     # dilatazione 1, 2, 4, ...
            ci = c_in if i == 0 else canali
            strati.append(BloccoTCN(ci, canali, kernel, dilation=d))
        self.rete = nn.Sequential(*strati)
        self.testa = nn.Linear(canali, 1)  # dall'ultimo istante -> previsione

    def forward(self, x):                  # x: (batch, tempo), serie univariata
        h = self.rete(x.unsqueeze(1))      # (batch, canali, tempo)
        return self.testa(h[:, :, -1])     # ultimo istante -> (batch, 1)
```

Per verificare che la rete guardi quindici istanti, e non uno di più, si altera
bruscamente un solo punto della finestra e si osserva se l'uscita cambia.

```python
torch.manual_seed(0)
tcn = TCN().eval()
x = torch.randn(1, 40)                  # una finestra di 40 istanti
with torch.no_grad():
    base = tcn(x)
    for indietro in (0, 14, 15, 20):    # quanti passi prima dell'ultimo
        x2 = x.clone()
        x2[0, -1 - indietro] += 5.0     # uno scossone in quel punto
        print(indietro, round((tcn(x2) - base).abs().item(), 4))
```

```text
0 1.1355
14 0.1235
15 0.0
20 0.0
```

Con l'alterazione a quattordici passi dall'ultimo istante l'uscita cambia
ancora, mentre a quindici passi non cambia più. È il campo recettivo
$1+(k-1)(2^L-1)=15$: oltre questo limite la rete, per costruzione, non vede
nulla.

L'addestramento segue il consueto ciclo di discesa del gradiente del
{doc}`training loop di PyTorch </PyTorch/addestramento>`. La serie si divide in
coppie formate dalla finestra dei giorni passati e dal valore del giorno
successivo, rispettando la separazione temporale descritta nella sezione sulla
validazione, senza mai mescolare futuro e passato. Poi si forniscono le
finestre al modello e si avvicinano le sue uscite ai valori corretti,
misurando la distanza con l'errore quadratico (`nn.MSELoss`) e affidando la
correzione dei pesi a `torch.optim.Adam`.

Per trasformare la TCN in un modello probabilistico, sull'esempio di DeepAR,
le si fanno produrre due numeri invece di uno: il valore centrale e l'ampiezza
dello scostamento possibile. L'ampiezza passa per una funzione che la mantiene
positiva, come l'esponenziale o la softplus. Cambia anche l'obiettivo
dell'addestramento: non più «avvicina la previsione al valore vero», ma «rendi
il valore vero il più probabile possibile secondo il ventaglio che stai
dichiarando». In termini tecnici, si sostituisce l'MSE con la
log-verosimiglianza gaussiana cambiata di segno. La larghezza che la rete
impara in questo modo va però controllata come ogni altra banda, con la
copertura empirica della sezione sulla validazione, perché nulla garantisce che
sia quella giusta.

Dalle reti ricorrenti ai foundation model le architetture cambiano, ma due
criteri restano validi: prevedere significa dichiarare l'incertezza, e nessun
modello, per quanto profondo, è esentato dal confronto con la linea di base
classica.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il deep learning conviene quando hai tante serie collegate fra loro (la
  catena di diecimila negozi, non il negozio di quartiere), quando i legami non
  sono semplici proporzioni, quando ci sono cause esterne che aiutano a
  prevedere, e quando ti serve un ventaglio di valori invece di un numero solo.
  Queste condizioni non servono tutte insieme, ma più ce ne sono, meglio è. Su
  poche serie corte i metodi classici spesso restano i migliori.
- Fra i metodi classici e le reti c'è una terza famiglia, che su moltissimi
  problemi aziendali basta. Prophet non cerca la regola con cui un giorno
  genera il successivo: prende il calendario e vi disegna sopra una curva fatta
  di pezzi che si possono esaminare uno per uno (una tendenza spezzata, le
  stagioni, le festività). Per questo i buchi nei dati non gli creano problemi
  {cite}`taylor2018forecasting`, mentre i valori anomali vanno tolti. Per lo
  stesso motivo, su una serie in cui il valore di oggi somiglia molto a quello
  di ieri, trascura l'informazione più utile che ha, quella che un ARIMA invece
  usa.
- Le reti ricorrenti leggono la serie un giorno alla volta e conservano una
  memoria di ciò che hanno letto, ma sulle storie lunghe quella memoria
  sbiadisce, e le reti sono lente da addestrare. Le TCN
  {cite}`bai2018empirical` rimediano a tutti e due i difetti leggendo il diario
  a salti che raddoppiano: con finestre di due giorni, quattro strati ne vedono
  sedici, dieci ne vedono più di mille, e nessuno strato può guardare in
  avanti. Oltre quei giorni, però, non vedono nulla, mentre una rete ricorrente
  lascia sbiadire il passato lontano senza cancellarlo.
- DeepAR {cite}`salinas2020deepar` addestra una sola rete su tutte le serie
  insieme, e invece di un numero prevede un ventaglio di futuri possibili: tira
  i dadi molte volte, ripartendo ogni volta dal valore appena estratto, e poi
  legge il ventaglio. Su una serie che rientra sempre verso la propria media,
  il ventaglio si allarga rapidamente nei primi passi e poi quasi si ferma,
  avvicinandosi a una larghezza massima che non supera mai.
- N-BEATS {cite}`oreshkin2020nbeats` pela la serie a strati, come una cipolla:
  ogni blocco spiega quello che può e passa al successivo quello che resta. Ha
  anche un vantaggio raro per una rete: si può fare in modo che mostri quanta
  parte della previsione è tendenza e quanta è ciclo.
- Sui Transformer per le serie serve cautela: una retta ben usata li ha
  battuti su molti banchi di prova {cite}`zeng2023transformers`, e su uno di
  quei banchi, i cambi fra valute, i Transformer non si sono nemmeno accorti
  che l'ordine dei giorni era stato mescolato: su quella serie non stavano
  usando l'ordine del tempo. I foundation model come Chronos
  {cite}`ansari2024chronos` imparano la «grammatica» dei fenomeni temporali su
  milioni di serie e poi prevedono serie mai viste: è un campo promettente e
  giovane, ancora aperto.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il deep learning conviene in presenza di molte serie collegate, relazioni
  non lineari e covariate esterne, e quando serve una previsione
  probabilistica; su poche serie corte i metodi classici spesso prevalgono
  ancora. Il modello globale non è una prerogativa delle reti: alla M5 hanno
  vinto alberi potenziati globali. Fra i metodi statistici e le reti si
  collocano i modelli additivi decomponibili (Prophet
  {cite}`taylor2018forecasting`), che sono regressioni sul tempo e non sui
  valori passati: sono robusti ai dati
  mancanti ma non agli outlier, che assorbono come cambi di tendenza, e sono
  ciechi all'autocorrelazione a breve.
- Le RNN/LSTM {cite}`hochreiter1997long` fanno forecasting *seq-to-one* o
  *seq-to-seq*, ma hanno difficoltà sugli orizzonti lunghi e un addestramento
  sequenziale. Le TCN {cite}`bai2018empirical` usano convoluzioni causali
  dilatate, con un campo recettivo esponenziale nella profondità:
  $1+(k-1)(2^L-1)$ con una convoluzione per livello, il doppio meno uno con le
  due del blocco originale. In addestramento la loro profondità sequenziale è
  $O(L)$ invece di $O(n)$. Per costruzione, però, oltre il campo recettivo non
  arriva alcuna informazione: dove una ricorrente attenua, una TCN tronca.
- DeepAR {cite}`salinas2020deepar` è una RNN autoregressiva globale (una rete
  per molte serie) che emette una distribuzione; la previsione multi-passo
  avviene per campionamento ancestrale. Per un processo lineare e gaussiano a
  parametri noti la banda segue la varianza dell'errore a $h$ passi,
  $\sigma^2\sum_{j<h}\psi_j^2$. Se il processo ha una radice unitaria, la banda
  si allarga senza limite. Se è stazionario, la banda tende dal basso alla
  larghezza di regime, pari a $2 z_{1-\alpha/2}$ volte la deviazione standard
  del processo: l'AR(1) del giocattolo non la raggiunge in nessun numero finito
  di passi, mentre un MA($q$) la raggiunge al passo $q+1$, quando i $\psi_j$ si
  annullano. Nella rete vera, che non è lineare, la banda si ricava soltanto
  dalle traiettorie campionate.
- N-BEATS {cite}`oreshkin2020nbeats` usa blocchi di soli MLP (percettroni
  multistrato: pile di strati densi) con doppio residuo
  backcast/forecast, ed è interpretabile quando la base è vincolata. Il suo
  contributo riguarda il meccanismo: per battere gli ibridi statistico-neurali
  non era necessario innestare componenti statistiche dentro la rete. Il
  risultato sulla M4 viene però da un insieme di 180 reti, e regge anche con
  18.
- Sui Transformer per le serie occorre cautela. La famiglia LTSF-Linear di Zeng
  e colleghi (il modello lineare semplice e la sua variante con decomposizione,
  DLinear) li eguaglia o li supera su nove dataset
  {cite}`zeng2023transformers`, con una finestra passata più lunga della loro.
  Le due prove che spiegano il risultato, la prima sul lineare semplice e la
  seconda su tutta la famiglia, indicano che su quei banchi i Transformer non
  sempre sfruttavano l'ordine temporale: su una serie il mescolamento
  dell'ingresso non li peggiora, e l'allungamento della finestra non li
  migliora. Il TFT {cite}`lim2021temporal` resta utile per covariate multiple e
  interpretabilità, purché i suoi pesi di attenzione si leggano come indizio e
  non come prova {cite}`jain2019attention`. I foundation model come Chronos
  {cite}`ansari2024chronos` promettono un forecasting *zero-shot*, che va
  valutato soltanto sui dataset tenuti fuori dall'addestramento: è un campo
  promettente ma giovane, ancora aperto.
```

`````

Tutti questi modelli hanno come materia prima la storia del fenomeno,
accompagnata da pochi altri dati: il periodo di un ciclo, un calendario, le
date delle feste, qualche informazione esterna. Nessuno ha spiegato al modello
perché la marea sale, eppure la marea si prevede lo stesso, finché le
regolarità si mantengono. (A dire il vero, la macchina di Kelvin conteneva una
parte di quella spiegazione: i periodi delle sue onde venivano
dall'astronomia, e dalle misure si ricavavano soltanto l'ampiezza e la fase di
ciascuna.) Nel {doc}`capitolo sulle PINN </PINN/overview>` la spiegazione che
qui mancava entra nell'addestramento, sotto forma di equazione.

[^banda-limite]: Un AR(1) con $|\phi|<1$ ha
    varianza di lungo periodo $\sigma^2/(1-\phi^2)$, che con $\sigma=1$ e
    $\phi=0{,}6$ dà una deviazione standard di $1{,}25$; una banda all’80% è
    larga $2\times 1{,}2816$ deviazioni standard, e quindi al limite vale
    $3{,}20$. A $h$ passi la deviazione standard vale
    $\sigma\sqrt{(1-\phi^{2h})/(1-\phi^2)}$, e il rapporto fra le due è
    $\sqrt{1-\phi^{2h}}$, che a cinque passi (quindi con l'esponente $10$, non
    $5$) vale $0{,}997$. La banda vera al terzo, quarto e quinto passo è dunque
    $3{,}13$, $3{,}18$, $3{,}19$: cresce ancora, ma solo di centesimi, e il
    campionamento non riesce più a distinguere queste differenze.

[^date-nbeats]: L'articolo circolò online nel 2019 e fu presentato in
    conferenza l'anno dopo; a DeepAR era successa una cosa simile, con tre anni
    e una rivista al posto di una conferenza. Questi due lavori sono datati
    alla prima circolazione, che è la data in cui l'idea è entrata nel campo.
    Quando le due date si allontanano e la distanza conta, il testo lo
    dichiara; la voce in bibliografia resta invece quella della pubblicazione,
    ed è normale che le due date non coincidano.
