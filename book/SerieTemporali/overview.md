---
titolo_ricerca: "Serie temporali e forecasting: dalla statistica alle reti"
descrizione: "Che cos'è una serie temporale e come si fa forecasting: i problemi
  tipici, perché è un compito difficile e il passaggio dai modelli classici alle
  reti."
---
# Il futuro nei numeri: serie temporali e forecasting

```{image} ../figures/aperture/serie-temporali.png
:class: pt-apertura only-light
:width: 100%
:alt: Una macchina di pulegge e corde che traccia una linea ondulata su una striscia di carta.
```

```{image} ../figures/aperture/serie-temporali-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una macchina di pulegge e corde che traccia una linea ondulata su una striscia di carta.
```

Negli anni Settanta dell'Ottocento William Thomson, professore a Glasgow, fece
costruire a Londra una macchina di ottone, corde e pulegge che prevedeva le
maree. Thomson, passato alla storia come Lord Kelvin, aveva studiato anni di
misure del livello del mare e aveva scomposto il livello nella somma di tante
oscillazioni regolari: quella lunare, quella solare e altre minori. Bastava
girare una manovella, e la macchina sommava meccanicamente queste oscillazioni
fino a *disegnare la marea di un anno intero prima che accadesse*. Su questa
idea poggia tutta la previsione delle serie temporali: il futuro si stima dal
passato, purché il passato conservi delle regolarità.

Prevedere è un'attività antica. Il contadino che osserva il cielo per decidere
quando seminare, il mercante che cerca di anticipare il prezzo del grano, il
meteorologo che traccia le isobare (le linee che uniscono i punti di uguale
pressione, dalle quali si capisce dove si sta spostando il tempo): tutti
studiano la storia di un fenomeno per stimarne l'andamento futuro. In inglese
questa attività si chiama **forecasting**, ed è la parola che si incontra nella
letteratura e nel codice.

Una procedura sistematica per costruire i modelli di previsione arriva nel 1970,
con un libro di George Box e Gwilym Jenkins che sarebbe diventato un classico
dell'econometria (la statistica applicata ai fenomeni economici) e
dell'ingegneria {cite}`box2015time`. Il loro metodo consiste nel riconoscere
quale forma ha la serie, nello stimare i parametri del modello e nel verificare
che nei dati non resti nulla che il modello abbia trascurato. Non era la prima
idea di previsione statistica: già nel 1927 George Udny Yule, studiando le
macchie solari, spiegava ogni valore con quelli che lo precedono, un
procedimento che prende il nome di **autoregressione**. Il contributo di Box e
Jenkins è una procedura completa, che indica come scegliere il modello invece
di lasciare che ciascuno ne inventi uno diverso ogni volta.

Dal 1982 lo statistico greco Spyros Makridakis mette alla prova questi metodi
su larga scala con le **competizioni M**, gare pubbliche di previsione su serie
reali: un migliaio nella prima edizione, centomila nella quarta, del 2018
{cite}`makridakis2020m4`. La lezione che ne è uscita riguarda la tecnica, ma
anche l'atteggiamento di chi prevede, che deve essere umile: nessun modello
prevale sempre sugli altri, e dichiarare *quanto* si è incerti è importante
come la previsione stessa.

## Che cos'è una serie temporale

Il punto di partenza è la forma dei dati: valori che arrivano uno dopo l'altro
nel tempo, e che vanno letti in quell'ordine.

`````{tab} Elementare

In un diario ogni riga porta una data: puoi segnarci il peso ogni mattina, la
temperatura ogni ora, il numero di scontrini che un negozio emette ogni giorno.
Una **serie temporale** è questo: una fila di numeri, ciascuno con
accanto il momento in cui è stato misurato.

Nell'apprendimento supervisionato (riconoscere gatti, filtrare lo spam) gli
esempi erano palline estratte da un'urna, come nella
{doc}`sezione sui dati che cambiano
</MachineLearning/dati-che-cambiano>`: potevi rimescolarle a piacere senza
perdere nulla, perché l'ordine non contava. Con una serie temporale invece
l'ordine *è* il dato: la temperatura di oggi somiglia a
quella di ieri, e [se mescoli le date distruggi l'informazione che ti
serve]{.pt-matita}.

C'è poi una seconda differenza: le palline uscivano tutte dalla stessa urna,
oggi come l'anno scorso, mentre il negozio del diario cambia nel tempo. Apre
una filiale, oppure un concorrente apre un negozio di fronte, e da quel momento
gli scontrini seguono un'altra regola.

`````

`````{tab} Superiore

Una **serie temporale** è una sequenza di osservazioni $x_1, x_2, \dots, x_T$
indicizzate da un tempo discreto $t$, di solito a passo costante (orario,
giornaliero, mensile). In termini formali, la serie è la realizzazione di un
processo stocastico $\{X_t\}_{t \in \mathbb{Z}}$, cioè di una famiglia di
variabili casuali ordinate nel tempo.

Le variabili $X_t$, tuttavia, non sono indipendenti e identicamente distribuite
(non sono i.i.d.). Tutto l'apprendimento supervisionato incontrato nel capitolo
sul Machine Learning si fonda, in modo esplicito o implicito, sull'ipotesi che
gli esempi $(\mathbf{x}^{(i)}, y^{(i)})$ siano campionati in modo indipendente
da un'unica distribuzione; è questa ipotesi a rendere lecito mescolarli e
dividerli a caso fra *train* e *test*. Nelle serie temporali l'ipotesi viene
meno in due modi: le osservazioni sono dipendenti ($X_t$ è correlata con
$X_{t-1}, X_{t-2}, \dots$) e la loro distribuzione può cambiare nel tempo.
[Quasi tutte le tecniche del capitolo nascono per tenere conto di questa doppia
violazione]{.pt-matita}.

`````

## I problemi che si pongono

L'espressione «serie temporale» descrive soltanto la forma dei dati. Sugli
stessi dati si possono porre domande diverse, e ciascuna richiede strumenti
propri e un proprio modo di valutare il risultato.

I compiti sono quattro, e il più importante è il forecasting: stimare i valori
*futuri* della serie a partire da quelli passati. È l'unico dei quattro in cui
si stima la serie stessa in istanti che devono ancora venire. Accanto al
forecasting ci sono gli altri tre:

- **Classificazione di serie**, cioè assegnare un'etichetta a un'intera
  sequenza: stabilire, ad esempio, se un elettrocardiogramma è normale o
  aritmico, o se una vibrazione del motore segnala un guasto imminente.
- **Rilevamento di anomalie**, cioè individuare i punti in cui la serie si
  comporta in modo inatteso, come un pagamento fraudolento con una carta, un
  picco anomalo di traffico o un sensore guasto che dà valori assurdi.
- **Imputazione**, cioè ricostruire i valori mancanti *dentro* la serie, come
  quando un sensore si spegne per qualche ora e lascia nei dati dei vuoti da
  riempire.

Quanto al forecasting, la sua difficoltà dipende da due scelte, che esaminiamo
una alla volta.

`````{tab} Elementare

La prima scelta riguarda quante grandezze osservi insieme. Se prevedi la
temperatura di domani usando soltanto le temperature passate, il caso è
**univariato**: c'è una sola grandezza che cambia nel tempo. Spesso però
conviene osservarne diverse insieme (temperatura, umidità, pressione), perché
ciascuna aiuta a prevedere le altre, e allora il caso è **multivariato**.

La seconda scelta riguarda quanto lontano vuoi arrivare. Prevedere il valore di
domani è una previsione a *passo singolo*; prevedere l'intera settimana che
verrà è una previsione *a più passi*.

Per prevedere tutta la settimana, fino a domenica, ci sono due strade
fondamentali. Nella prima prevedi lunedì, tratti il valore previsto come se
l'avessi misurato e da lì prevedi martedì, poi prosegui allo stesso modo fino a
domenica. Questa strada richiede un solo metodo, ma se il metodo ha un difetto
e su lunedì sbaglia di due gradi, quei due gradi entrano nella previsione di
martedì, e gli errori si accumulano fino a domenica. Nella seconda strada
costruisci un metodo apposta per domenica, che usa soltanto i giorni misurati
davvero. Te ne serve uno per ogni giorno, e nessuno eredita gli errori degli
altri; ciascuno però impara per conto proprio, e due giorni vicini possono
ricevere previsioni che non vanno d'accordo.

Se il metodo descrive bene un fenomeno semplice, le due strade arrivano alla
stessa previsione, e la prima con un metodo solo. Quale delle due sbagli meno
sui dati veri lo si scopre provando.

Nemmeno con un metodo costruito apposta, però, domenica si prevede con la
stessa precisione di lunedì: [da lunedì a domenica ci sono sette giorni che
nessuno ha ancora visto, e ciascuno aggiunge la propria
incertezza]{.pt-matita}. Lo si vede nelle previsioni del tempo: a un giorno
sono quasi sempre giuste, a dieci giorni molto meno.

Questa incertezza non cresce sempre senza limite. La temperatura di una città
tende a tornare verso un suo valore di riposo, e a marzo non arriverà mai a
cento gradi. Se a marzo, un anno con l'altro, la temperatura sta fra i 10 e i 18
gradi, la previsione per un marzo fra dieci anni è quell'intervallo, e
l'incertezza non diventa più ampia di così.

Il prezzo di un'azione, invece, non ha un valore di riposo: dopo un crollo
riparte dal livello a cui è sceso, senza tendere a risalire a quello di prima.
Per questo l'incertezza sul prezzo continua a crescere man mano che guardi più
lontano.

`````

`````{tab} Superiore

Nel caso univariato la serie è scalare, $x_t \in \mathbb{R}$; nel caso
multivariato è vettoriale, $\mathbf{x}_t \in \mathbb{R}^N$, dove $N$ è il
numero di serie osservate insieme, e l'obiettivo è sfruttare la correlazione
fra le $N$ componenti. Quanto all'orizzonte, la previsione a un passo
(*one-step*) stima

$$
\hat{x}_{T+1} = f(x_1, \dots, x_T),
$$

mentre quella a più passi (*multi-step*), su un orizzonte $h$, stima l'intero
blocco $\hat{x}_{T+1}, \dots, \hat{x}_{T+h}$. Le due strategie principali sono
la previsione diretta, che stima un modello distinto per ciascun orizzonte, e la
previsione ricorsiva, che riapplica un unico modello a un passo usando come
input le proprie previsioni,

$$
\hat{x}_{T+j} = f(x_1, \dots, x_T, \hat{x}_{T+1}, \dots, \hat{x}_{T+j-1}),
$$

dove $j$ è il passo corrente e va da $1$ a $h$. La strategia ricorsiva è
economica, perché richiede un solo modello, ma è soggetta
all’**accumulo dell'errore** (*error compounding*): l'errore commesso al passo
$j$ entra nell'input del passo $j+1$ e si propaga.

Su un modello lineare ben specificato e a parametri noti, tuttavia, la
ricorsione non perde nulla: la media condizionata di un AR si propaga per
linearità, e la ricorsione *è* la previsione ottima. La perdita nasce in due
punti, che vanno tenuti distinti. Il primo è la non linearità: in una
ricorsione $x_{t+1} = f(x_t) + \varepsilon_{t+1}$ reinserire come input la
previsione puntuale produce in generale una media sbagliata, perché di solito
$\mathbb{E}[f(X)] \neq f(\mathbb{E}[X])$; per questo i modelli probabilistici
come DeepAR campionano traiettorie invece di propagare la media. Il secondo è
la specificazione: se il modello a un passo è sbagliato, l'errore di
specificazione viene riapplicato $h$ volte, mentre la strategia diretta stima
per ogni orizzonte la migliore proiezione di $x_{T+h}$ sul passato, e resta
robusta dove la ricorsiva se ne allontana.

D'altra parte la strategia diretta ha più varianza, perché stima un modello per
ogni orizzonte senza alcun vincolo di coerenza fra orizzonti vicini. Inoltre
non sfugge all'errore di stima: il coefficiente $\hat\phi_h$ di una regressione
di $x_{t+h}$ su $x_t$ è distorto in campione finito, di solito verso il basso,
come lo è $\hat\phi^{\,h}$, e ripetere la stima su altri campioni non elimina
la distorsione. In definitiva la ricorsiva è la più efficiente quando il
modello a un passo è ben specificato, la diretta la più robusta quando non lo
è, e quale delle due prevalga sui dati reali è una questione empirica
{cite}`marcellino2006comparison`.

Per una ragione diversa, che non dipende dall'errore di stima e vale per tutte
le strategie, compresa la diretta, l'incertezza cresce con l'orizzonte: [fra
$T$ e $T+h$ cadono $h$ innovazioni non ancora osservate, e i loro contributi
si sommano]{.pt-matita}. Consideriamo un
processo lineare causale, che si scrive $x_t = \mu +
\sum_{j\ge0}\psi_j\,\varepsilon_{t-j}$ con $\psi_0 = 1$ ed $\varepsilon_t$
rumore bianco di varianza $\sigma^2$; è la sua rappresentazione a media mobile
infinita, $\mathrm{MA}(\infty)$. A parametri noti, l'errore della migliore
previsione lineare a $h$ passi è $e_{T+h} =
\sum_{j=0}^{h-1}\psi_j\,\varepsilon_{T+h-j}$, e la sua varianza

$$
\mathrm{Var}(e_{T+h}) = \sigma^2 \sum_{j=0}^{h-1} \psi_j^2
$$

non decresce mai con $h$ {cite}`hyndman2021forecasting`. Se $\sum_j \psi_j^2 <
\infty$, cioè se il processo è stazionario, la varianza converge a
$\mathrm{Var}(x_t)$ e la banda di previsione tende a una larghezza limite; in
caso contrario cresce senza limite. Per un AR(1) i pesi sono $\psi_j = \phi^j$
e la varianza vale $\sigma^2(1-\phi^{2h})/(1-\phi^2)$; per la passeggiata
aleatoria, che si scrive in quella forma solo a partire da un istante iniziale,
i pesi sono tutti uguali a uno, la varianza vale $h\sigma^2$ e la banda si
allarga come $\sqrt{h}$. Con innovazioni gaussiane, infine, la banda al livello
$1-\alpha$ è $\hat{x}_{T+h} \pm
z_{1-\alpha/2}\,\sigma\big(\sum_{j<h}\psi_j^2\big)^{1/2}$.

`````

## Perché è un problema diverso (e difficile)

Le serie temporali meritano un capitolo a sé, e non un paragrafo dentro il
Machine Learning, perché due loro proprietà violano, ciascuna a suo modo,
un'ipotesi che altrove davamo per scontata.

La prima è l’**autocorrelazione**, cioè la correlazione fra la serie e una sua
copia spostata indietro di $k$ passi, che si indica con $\rho_k$. Il numero $k$
si chiama **ritardo** (*lag*), il termine che compare nel codice e nei manuali.
Il calcolo ricalca quello di una correlazione fra due file di numeri, la serie
e la sua copia spostata, accoppiate elemento per elemento: il primo valore con
il primo, il secondo con il secondo, e così via. A differenza di quanto accade
in una correlazione ordinaria, però, la media e la somma dei quadrati degli
scarti si calcolano una volta sola, su tutta la serie. Stimata su $n$ punti di
media $\bar{x}$, l'autocorrelazione è

$$
\hat\rho_k = \frac{\sum_{t=k+1}^{n} (x_t - \bar{x})(x_{t-k} - \bar{x})}
{\sum_{t=1}^{n} (x_t - \bar{x})^2} .
$$

In altri termini, si sottrae la media da ogni valore, si moltiplicano a due a
due i valori che distano $k$ passi, si sommano i prodotti e si divide per la
somma dei quadrati degli scarti, una divisione che mantiene il risultato fra
$-1$ e $+1$.

Consideriamo ad esempio la serie $2, 4, 2, 4, 2, 4$, che ha media $3$ e scarti
$-1, +1, -1, +1, -1, +1$. Con un passo di ritardo ogni scarto viene accoppiato
a uno di segno opposto: i cinque prodotti valgono tutti $-1$, la somma dei
quadrati degli scarti vale sei, e quindi $\hat\rho_1 = -5/6 \approx -0{,}83$. È
un legame rovesciato, perché a un valore alto segue regolarmente un valore
basso. Con due passi di ritardo ogni scarto ritrova uno scarto dello stesso
segno, i quattro prodotti valgono $+1$ e $\hat\rho_2 = 4/6 \approx 0{,}67$.
L'autocorrelazione è il modo più diretto di vedere quanto una serie sia lontana
dai dati indipendenti dell'apprendimento supervisionato.

Calcoliamo ora l'autocorrelazione su una serie sintetica, che cresce lentamente
e ha un ciclo di dodici passi. Il programma stampa sei righe: il coefficiente a
un passo sulla serie così com'è; i coefficienti a uno, sei e dodici
passi dopo aver tolto la tendenza, cioè la crescita lenta (la serie `detrend` è
la serie meno la retta che ne segue la crescita); il coefficiente a un passo
con le date rimescolate; infine, quanto oscilla un coefficiente prodotto dal
solo caso.

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200
t = np.arange(n)
# serie sintetica: tendenza + stagionalità (periodo 12) + rumore
serie = 0.05 * t + 2.0 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.5, n)

def autocorr(x, lag):
    x = x - x.mean()
    return np.sum(x[lag:] * x[:-lag]) / np.sum(x * x)

print(f"autocorrelazione a lag 1:   {autocorr(serie, 1):.3f}")

# la tendenza gonfia ogni confronto: la togliamo (sottraendo la retta
# che segue la salita) e rifacciamo il conto, a un passo e sul ciclo
detrend = serie - np.polyval(np.polyfit(t, serie, 1), t)
print(f"senza tendenza, a lag 1:    {autocorr(detrend, 1):.3f}")
print(f"senza tendenza, a lag 6:    {autocorr(detrend, 6):.3f}")
print(f"senza tendenza, a lag 12:   {autocorr(detrend, 12):.3f}")

# rimescolando l'ordine, la dipendenza temporale svanisce
mescolata = rng.permutation(serie)
print(f"lag 1, date rimescolate:    {autocorr(mescolata, 1):.3f}")

# e quanto vale una somiglianza dovuta al solo caso? si rimescola duemila
# volte e si guarda di quanto oscilla il coefficiente
caso = np.random.default_rng(1)
prove = [autocorr(caso.permutation(serie), 1) for _ in range(2000)]
print(f"oscillazione del caso:      {np.std(prove):.3f}"
      f"   (1 diviso radice di n: {1 / np.sqrt(n):.3f})")
```

```text
autocorrelazione a lag 1:   0.942
senza tendenza, a lag 1:    0.778
senza tendenza, a lag 6:    -0.869
senza tendenza, a lag 12:   0.826
lag 1, date rimescolate:    0.143
oscillazione del caso:      0.070   (1 diviso radice di n: 0.071)
```

Sulla serie ordinata l'autocorrelazione a un passo vale $0{,}94$, quasi il
massimo: ogni valore anticipa quasi perfettamente il successivo. Una parte di
questo valore, però, è dovuta alla tendenza. In una serie che cresce sempre,
infatti, due giorni consecutivi si somigliano più di due giorni presi a caso in
tutta la sua storia, e questo accade anche quando la serie non ha nessuna
memoria vera. Per eliminare l'effetto della tendenza si traccia la retta che
segue meglio la crescita e, di ogni punto, si tiene soltanto la distanza, sopra
o sotto, da quella retta; nel programma basta una riga. Sulla serie che resta
il coefficiente scende a $0{,}78$, un valore ancora alto: la dipendenza fra
valori vicini è reale, e la tendenza ne spiega soltanto una parte.

Anche per studiare la stagionalità bisogna prima togliere la
retta, perché altrimenti la tendenza terrebbe alta l'autocorrelazione a
qualunque ritardo. Tolta la retta, il contrasto è netto: con sei passi di
ritardo, cioè mezzo ciclo, la serie e la sua copia si trovano in punti opposti
del ciclo (dove una ha un picco, l'altra ha un avvallamento), e
l'autocorrelazione è fortemente negativa, $-0{,}87$. Con dodici passi di
ritardo, cioè un ciclo intero,
l'autocorrelazione torna alta, $0{,}83$, perché dopo un ciclo il fenomeno si
ritrova al punto di partenza.

Rimescoliamo adesso le date, cioè teniamo gli stessi duecento numeri e li
rimettiamo in ordine casuale: il coefficiente crolla a $0{,}14$. Non è
esattamente zero, né poteva esserlo, perché fra duecento numeri rimescolati
qualche somiglianza dovuta al caso compare sempre. Per sapere quanto sia
grande, il programma ripete il rimescolamento duemila volte invece di una: il
coefficiente oscilla attorno a zero con una deviazione standard di $0{,}070$, e
la teoria prevede $1/\sqrt{n}$, cioè $0{,}071$ con duecento punti.

Il valore teorico viene dalla legge con cui diminuisce l'errore di ogni
media, quella della {doc}`sezione su probabilità e statistica
</Matematica/probabilita-statistica>`. La legge vale anche qui perché, su una
serie senza memoria, $\hat\rho_1$ è in sostanza la media di $n$ prodotti
incorrelati fra loro.

Ne ricaviamo un criterio per leggere qualunque coefficiente: un valore compreso
entro $\pm 2/\sqrt{n}$, qui quattordici centesimi, non si distingue dal caso. I
programmi di statistica disegnano questa fascia attorno allo zero nel grafico
dei coefficienti. Il nostro $0{,}14$ cade sul bordo della fascia: è una
somiglianza del tipo che il caso produce da solo, una volta su venti circa,
quando si rimescolano duecento numeri. Del valore $0{,}94$ di partenza, invece,
non è rimasto niente: [gli stessi identici valori, messi in un altro ordine,
non permettono più di prevedere nulla]{.pt-matita}, perché la prevedibilità
della serie stava nel loro ordine.

I tre ritardi esaminati sono solo alcuni dei possibili, e il criterio del caso
vale per tutti: la {numref}`fig-copia-che-scivola` mostra l'autocorrelazione a
ogni ritardo, dal primo al ventiquattresimo, con la fascia disegnata attorno
allo zero. Su ventiquattro barre, una che ne esca di poco è da attendersi anche
per puro caso.

```{figure} ../figures/copia-che-scivola.svg
:name: fig-copia-che-scivola
:alt: "In alto una serie temporale ondulata e una sua copia di un altro colore, che scivola verso destra un passo alla volta: quando lo scorrimento è di sei passi le due onde sono capovolte, cresta contro avvallamento, e quando è di dodici tornano a sovrapporsi. In basso un correlogramma si riempie di pari passo, una barra per ogni scorrimento: parte da uno, scende fino a un minimo profondamente negativo a sei, risale a un massimo a dodici e ripete l'onda più smorzata fino a ventiquattro. Una fascia grigio chiaro attorno allo zero segna i valori che non si distinguono dal caso."
:width: 100%

Sopra, la serie e la stessa serie in ritardo: a sei passi le due onde sono
capovolte, a dodici tornano a sovrapporsi. Sotto, l'autocorrelazione a ogni
ritardo, in cui la stagionalità compare come un'onda che scende, risale e si
smorza, con il periodo del ciclo. I valori dentro la fascia grigia non si
distinguono dal caso.
```

Poiché la prevedibilità sta nell'ordine, nel forecasting futuro e passato non
si mescolano mai. La regola viene dimenticata soprattutto dove il danno è
maggiore, cioè quando si valuta il modello (la validazione). Supponiamo di
giudicarlo facendogli prevedere dei giorni che stanno *in mezzo* a quelli su
cui è stato addestrato: gli chiediamo di riempire un vuoto conoscendo i valori
ai due estremi, un compito diverso, e più facile, rispetto a prevedere il
seguito. Il voto che ne esce è quindi troppo alto, e nessuno se ne accorge
finché il modello non viene usato sul
futuro vero. La {doc}`sezione su validazione e feature
</SerieTemporali/validazione-e-feature>` tratta l'argomento per esteso; qui
basta la regola: si addestra sul prima e si verifica sul dopo, mai il
contrario.

La seconda proprietà è la **non stazionarietà**, ed è quella che mette in crisi
i metodi statistici classici, descritti nella {doc}`sezione su componenti e
modelli classici </SerieTemporali/componenti-e-classici>`.

`````{tab} Elementare

Un fiume la cui portata oscilla attorno allo stesso valore medio, con piene e
magre sempre della stessa ampiezza, è un fiume «stabile»: chi lo studia oggi
può usare le stesse regole di chi lo studiava vent'anni fa. Perché il fiume sia
stabile devono restare fermi il valore attorno a cui oscilla la portata,
l'ampiezza delle oscillazioni e il modo in cui due giorni si somigliano. La
somiglianza deve dipendere soltanto da quanto i due giorni distano fra loro, e
non da dove cadono nel calendario: due giorni consecutivi si somigliano allo
stesso modo, che siano di marzo o di settembre. I tecnici chiamano questa
stabilità **stazionarietà**.

Molte serie reali non sono così. Il prezzo di una casa cresce di decennio in
decennio, cioè la media sale: c'è una **tendenza**. I consumi di gelato salgono
ogni estate e calano ogni inverno: è la **stagionalità**. Ogni tanto, infine,
una crisi o una pandemia cambia le regole all'improvviso, e si ha un **cambio
di regime**. Buona parte del lavoro di chi analizza una serie consiste nel
togliere tendenza e stagionalità, per riportarla a qualcosa di stabile.

Per togliere una tendenza ci sono due modi, e non si possono scambiare. Se il
livello del fiume sale lungo una linea regolare, tracci quella linea e di ogni
giorno tieni soltanto la distanza del livello dalla linea, sopra o sotto. Se
invece ogni piena lascia per sempre il letto del fiume un po’ più alto o un po’
più basso di prima, una linea non basta, perché il letto continua a spostarsi
sotto di essa: allora lasci perdere il livello e guardi soltanto di quanto è
cambiato rispetto a ieri.

Per capire quale dei due casi hai davanti esistono due prove sui dati, chiamate
ADF e KPSS. Si leggono in coppia perché partono da sospetti opposti: l'ADF dal
sospetto che il letto si sposti, il KPSS dal sospetto che il fiume sia stabile.
Nessuna delle due, però, dà una certezza. Entrambe funzionano come un esame del
sangue, che può trovare un valore fuori posto ma non può garantire che tu stia
bene: ciascuna dice soltanto se l'acqua misurata dà motivo di abbandonare il
sospetto da cui è partita.

`````

`````{tab} Superiore

Sia $\{X_t\}$ un processo con momenti secondi finiti,
$\mathbb{E}[X_t^2] < \infty$, condizione senza la quale la definizione non
avrebbe senso. Il processo è **stazionario in senso debole** (*weakly
stationary*), o in covarianza, se i suoi primi due momenti non dipendono dal
tempo:

$$
\mathbb{E}[X_t] = \mu, \qquad
\mathrm{Var}(X_t) = \gamma(0), \qquad
\mathrm{Cov}(X_t, X_{t+k}) = \gamma(k) \;\; \forall t,
$$

cioè la media e la varianza sono costanti e l'autocovarianza $\gamma(k)$
dipende soltanto dal divario $k$ fra due istanti, non dalla loro posizione
assoluta. Su questa ipotesi poggia l'intera famiglia dei modelli ARMA. Le serie
reali la violano in tre modi ricorrenti. Una tendenza rende $\mu$ variabile nel
tempo; la stagionalità rende $\mu$ periodica e, quando ha una radice unitaria
stagionale, fa crescere la varianza con $t$; un cambio di regime, o rottura
strutturale, altera $\mu$, $\gamma(0)$ o entrambe, e a volte la dipendenza
stessa fra i valori, a partire da un certo istante.

La strategia standard consiste nel ricondurre la serie alla stazionarietà prima
di modellarla, e lo strumento dipende dalla violazione che si ha davanti. Una
tendenza *stocastica* è una radice unitaria, per cui ogni innovazione sposta il
livello per sempre: la si tratta con la differenziazione,
$\nabla x_t = x_t - x_{t-1}$, da cui viene la «I» (*integrated*) dell'ARIMA
{cite}`box2015time`. Una tendenza *deterministica*, in cui la serie oscilla
attorno a una retta, si tratta invece stimando la retta e conservando i
residui. La {doc}`sezione su componenti e modelli classici
</SerieTemporali/componenti-e-classici>` mostra perché scambiare i due
trattamenti non è affatto neutro.

Per decidere quale dei due casi si ha davanti esistono test appositi, ADF e
KPSS, che hanno ipotesi nulle opposte e vanno letti insieme; la procedura in
tre tempi di Box e Jenkins, nella forma in cui oggi si pratica, li usa al suo
primo passo. Nessuno dei due test, però, «dimostra» nulla, così come nessuna
diagnostica dimostra che un modello sia giusto: ciascuno dice soltanto se i
dati contengono prove contro la sua ipotesi nulla, che per l'ADF è la radice
unitaria e per il KPSS la stazionarietà.

`````

Autocorrelazione e non stazionarietà violano in modi distinti la stessa ipotesi
semplificatrice, quella su cui si fonda il resto del machine learning
supervisionato: che gli esempi siano indipendenti fra loro e provengano tutti
dalla stessa distribuzione. L'autocorrelazione viola l'indipendenza; la non
stazionarietà, di cui il cambio di regime è la forma improvvisa, viola
l'unicità della distribuzione. Una serie può avere l'una senza l'altra (una
serie stazionaria, ad esempio, può essere fortemente autocorrelata), e quasi
tutti i metodi del capitolo tengono conto di entrambe.

## Dai modelli classici alle reti

Per prevedere una serie esistono due grandi famiglie di metodi, i modelli
statistici classici e le reti neurali, e nella storia della disciplina sono
comparse in quest'ordine. Una terza famiglia, i modelli additivi come Prophet,
sta a metà strada e viene presentata insieme alle reti. In questo capitolo, fra
le due famiglie trova posto la valutazione, cioè il modo di dare un voto a una
previsione senza usare informazioni sul futuro, che serve a stabilire quale
metodo funziona.

1. **Componenti e modelli classici**: come si scompone una serie in tendenza,
   stagionalità e residuo, e i due metodi storici di riferimento, la famiglia
   ARIMA di Box e Jenkins e il lisciamento esponenziale nella forma di
   Holt-Winters. Ancora oggi sono la linea di base, cioè il termine di
   confronto semplice che un metodo più sofisticato deve battere per
   giustificare il lavoro in più che richiede.
2. **Validazione temporale e feature**, dove le *feature* sono le colonne della
   tabella che si fornisce in ingresso a un modello. La *k-fold* mescolata della
   {doc}`sezione su overfitting e validazione
   </MachineLearning/overfitting-validazione>`, che divide a caso gli esempi in
   gruppi e prova il modello su un gruppo per volta, qui di norma non va usata:
   la sezione spiega perché, e come si valida invece nel tempo, spostando in
   avanti il confine fra passato e futuro (è il *backtesting*). Mostra poi come
   si trasforma una serie in una tabella di questo tipo, con una colonna per il
   valore di ieri, una per la media degli ultimi giorni e una per il giorno
   della settimana: a quel punto la tabella può essere usata da tutti i modelli
   del {doc}`capitolo sul Machine Learning </MachineLearning/overview>`.
3. **Forecasting neurale e modelli additivi**: i modelli additivi come Prophet,
   che descrivono la serie in funzione del calendario; le reti convoluzionali
   che possono guardare solo all'indietro (TCN); le reti che, invece di un
   singolo numero, prevedono una distribuzione di probabilità sui valori futuri
   (DeepAR); le reti composte di soli strati densi (N-BEATS); i Transformer
   adattati alle serie, insieme al modello lineare che li ha messi in
   discussione; infine i foundation model (come Chronos), addestrati una volta
   sola su grandi collezioni di serie e poi usati su fenomeni che non hanno mai
   visto.

I metodi statistici classici sono trasparenti e, contro le attese, difficili da
battere. Quelli neurali richiedono molti dati, ma colgono regolarità più
complesse e, quando vengono addestrati insieme su migliaia di serie diverse,
applicano a ciascuna ciò che hanno imparato dalle altre. Le competizioni M
hanno mostrato che la rivalità fra le due famiglie è meno netta di quanto
sembri.

Nella quarta edizione, la M4, si confrontarono sessantuno metodi su centomila
serie. Non vinse né la statistica pura né il deep learning puro, ma un metodo
ibrido, l'ES-RNN di Slawek Smyl: per ogni serie il lisciamento esponenziale
della {doc}`sezione sui modelli classici
</SerieTemporali/componenti-e-classici>` stima il livello e la stagionalità, e
una rete ricorrente addestrata su tutte le serie insieme prevede il resto
{cite}`smyl2020hybrid`. Fra i primi classificati c'erano poi le combinazioni,
cioè le medie delle previsioni di più metodi, che facevano meglio dei metodi
singoli {cite}`makridakis2020m4`.

C'è poi una lezione che vale per tutti i metodi del capitolo: [una previsione
seria è un numero *con la sua incertezza*]{.pt-matita}. Un modello che dice
«domani 24 gradi» vale meno di uno che dice «domani fra 22 e 26 gradi, e sono
sicuro all’80%», perché il secondo dichiara anche quanto è incerto: quell’80%
significa che otto volte su dieci il valore vero cade dentro la forbice.

C'è però un limite: come la maggior parte degli intervalli di previsione,
quelli dei metodi del capitolo tendono a risultare più stretti del dovuto
{cite}`hyndman2021forecasting`, e la forbice che promette di contenere il
valore vero otto volte su dieci lo contiene meno spesso. Non è un difetto
inevitabile: si può misurare di quanto la forbice sia troppo stretta, e la
{doc}`sezione sulla validazione </SerieTemporali/validazione-e-feature>`
mostra come.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una serie temporale è una fila di numeri, ciascuno con accanto la data in cui
  è stato misurato. Gli esempi dell'apprendimento supervisionato si potevano
  rimescolare; qui, invece, l'ordine *è* l'informazione: se mescoli le date
  distruggi ciò che rendeva la serie prevedibile.
- Il compito principale è la previsione (*forecasting*): stabilire come
  proseguirà la serie, osservando una grandezza sola o molte insieme, per il
  solo giorno dopo o per l'intera settimana. Più lontano guardi, più giorni
  ancora da vedere ci sono in mezzo, e più l'incertezza cresce: fino a un
  limite, se il fenomeno torna sempre verso un suo valore di riposo, e senza
  fermarsi mai se non ce l'ha. Accanto alla previsione ci sono altri tre
  compiti: riconoscere a quale tipo appartiene una serie, trovare i punti
  anomali al suo interno e ricostruire i valori mancanti.
- La difficoltà ha due cause distinte: ogni valore è legato a quelli che lo
  precedono (l’autocorrelazione), e le regole cambiano nel tempo (una tendenza
  che sale, una stagione che torna, un cambio improvviso). Una serie si dice
  stabile, o *stazionaria*, quando oscilla sempre attorno allo stesso valore e
  con la stessa ampiezza, e quando la somiglianza fra due giorni dipende da
  quanto distano fra loro e non da dove cadono nel calendario.
- Quando si valuta un modello, futuro e passato non si mescolano: lo si
  addestra sul prima e lo si verifica sul dopo, sempre.
- Il capitolo procede in tre tappe: i modelli classici; come si valuta
  onestamente una previsione e come si trasforma una serie in una tabella;
  infine le reti neurali, insieme ai modelli che descrivono la serie in
  funzione del calendario. Le tappe hanno un filo comune: chi prevede dichiara
  anche quanto poco sa.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Una serie temporale è una sequenza di osservazioni ordinate nel tempo,
  realizzazione di un processo stocastico $\{X_t\}$. A differenza degli esempi
  i.i.d. del resto del machine learning, i suoi valori sono dipendenti e
  l'ordine *è* l'informazione: rimescolare i valori la distrugge.
- I compiti principali sono il forecasting (univariato o multivariato, a passo
  singolo o a più passi), la classificazione di serie, il rilevamento di
  anomalie e l'imputazione. Nella previsione a più passi l'incertezza cresce
  con l'orizzonte perché si sommano i contributi delle $h$ innovazioni non
  ancora osservate: la varianza dell'errore a $h$ passi è
  $\sigma^2\sum_{j<h}\psi_j^2$, non decresce mai e, su un processo stazionario,
  converge alla varianza del processo, per cui la banda si assesta su una
  larghezza limite. L'accumulo dell'errore (*error compounding*) della
  strategia ricorsiva è un fenomeno distinto: è la distorsione che il
  reinserimento delle previsioni introduce quando il modello è mal specificato
  o non lineare.
- Il problema è difficile perché l'ipotesi i.i.d. viene meno in due modi
  distinti: le osservazioni sono dipendenti (autocorrelazione) e la
  distribuzione cambia nel tempo (non stazionarietà: tendenza, stagionalità,
  cambi di regime). Un processo è stazionario in senso debole se media e
  varianza sono costanti e l'autocovarianza fra due istanti dipende solo dal
  loro divario $k$, non dalla loro posizione assoluta.
- Nella validazione non si mescolano futuro e passato: si addestra sul passato
  e si verifica sul futuro, sempre.
- Il capitolo procede in tre tappe: i modelli classici (ARIMA, Holt-Winters);
  la validazione temporale e le feature; il forecasting neurale e i modelli
  additivi (Prophet, TCN, DeepAR, N-BEATS, Transformer, foundation model). Il
  filo comune è che chi prevede dichiara anche la propria incertezza.
```

`````
