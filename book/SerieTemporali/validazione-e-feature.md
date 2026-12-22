---
titolo_ricerca: "Backtesting: validare un modello di serie temporali"
descrizione: "Perché mescolare i dati falsa la valutazione di una serie
  temporale, come si fa un backtesting cronologico e quali metriche e linee di
  base usare."
---
# Validare e rappresentare: backtesting e feature temporali

Un analista quantitativo presenta il grafico dei risultati di un suo modello:
un rendimento annuo del 40%, con una curva che sale regolare, quasi senza
oscillazioni. L'analista usa allora il modello per investire denaro vero, e nel
giro di un mese è in perdita. Rileggendo il codice si scopre la causa: una delle
variabili in ingresso era calcolata come media sull'intero periodo, futuro
compreso. Durante la prova, quindi, il modello «sapeva» già dove sarebbe andato
il prezzo, e per questo sul passato sembrava infallibile; sul futuro, dove
quell'informazione non c'era più, ha fallito.

L'errore ha un nome, ed è già stato descritto nella {doc}`sezione su
overfitting e validazione </MachineLearning/overfitting-validazione>`: è il
*data leakage*, la fuga di informazione dai dati su cui il modello sarà
valutato verso i dati su cui impara. Nelle serie temporali la fuga ha una
direzione precisa, dal futuro verso il passato, e per questo prende il nome di
**leakage temporale**.

Trend, stagionalità e autocorrelazione descrivono com'è fatta una serie, ma per
costruire una previsione e stabilire quanto vale servono le risposte ad altre
due domande. La prima è come si valuta una previsione senza usare informazioni
che vengono dal futuro. La seconda è come si rappresenta il tempo perché possa
usarlo un comune modello tabellare, come la regressione o gli alberi, che
riceve i dati sotto forma di tabella, una riga per ogni caso. Le colonne di
quella tabella si chiamano feature.

Alla prima domanda risponde un metodo di valutazione che si chiama
**backtesting** e consiste, come dice il nome, nel provare all'indietro. Ci si
colloca in un giorno del passato, si prevede ciò che sarebbe accaduto dopo e si
confronta la previsione con ciò che è accaduto davvero; poi si sposta quel
giorno in avanti e si ripete la prova.

## Perché mescolare i dati è un errore

Con i dati tabellari gli esempi si dividono in tre insiemi: l'insieme di
addestramento, su cui il modello impara; l'insieme di validazione, su cui si
regolano le sue scelte; l'insieme di test, su cui lo si valuta alla fine e che
fino ad allora non si usa. Prima della divisione gli esempi si mescolano, perché
un ordine già presente nel file (tutte le foto di gatti in fondo, per esempio)
renderebbe i tre insiemi sistematicamente diversi. La *k-fold cross-validation*
ripete la divisione più volte, mettendo da parte ogni volta una porzione diversa
dei dati, e calcola la media degli errori; la stima che ne risulta è così più
stabile.

Con le serie temporali, invece, è il rimescolamento a falsare la stima
dell'errore.

`````{tab} Elementare

Prepari uno studente a prevedere il meteo. Gli dai i dati di tutto l'anno
mescolati a caso: alcuni giorni servono per esercitarsi, altri per l'esame. Fra
i giorni d'esame c'è il 3 marzo, e fra quelli d'esercizio ci sono il 4 e il 5
marzo. Esercitandosi sul 4 e sul 5, lo studente ha visto che tempo ha fatto
subito dopo il 3: la sua previsione del 3 marzo sembrerà straordinaria, ma
soltanto perché conosceva già i giorni che venivano dopo.

Nella realtà le cose vanno diversamente: quando prevedi il meteo di domani,
conosci soltanto *oggi e i giorni prima*. [Non puoi esercitarti sui risultati
di domani per indovinare domani]{.pt-matita}. Mescolare i dati di una serie
temporale viola questa regola, perché mette futuro e passato nello stesso
mucchio, e ti dà un modello che sulla carta va benissimo e nella realtà
fallisce. In alcuni casi il danno è piccolo: a un modello molto semplice, che
guarda solo i giorni immediatamente precedenti e sbaglia soltanto per caso, i
giorni vicini non hanno niente da insegnare. Questi casi vanno comunque
verificati uno per uno, e nel dubbio il prima e il dopo non si mescolano.

`````

`````{tab} Superiore

Gli esempi di una serie sono ordinati e fortemente autocorrelati, e quindi
tutt'altro che indipendenti. Uno split casuale, o una k-fold con shuffle, mette
ad esempio nel training gli istanti $t+1, t+3, \dots$ e nel validation
l'istante $t$. Il modello osserva allora valori *successivi* all'istante che
deve prevedere, e sfrutta l'autocorrelazione per «interpolare» all'indietro. Ne
segue una stima dell'errore sistematicamente ottimista: è un caso di *data
leakage*, la stessa fuga di informazione per cui il test non si usa mai prima
della valutazione finale.

La regola è netta: [ogni dato usato per l'addestramento deve precedere nel tempo
ogni dato usato per la validazione]{.pt-matita}. Il confine fra training e
validation è quindi un istante $t_0$, e non il risultato di un'estrazione
casuale.

La regola ha tuttavia un ambito di validità preciso. Per un modello puramente
autoregressivo, i cui ingressi sono soltanto ritardi della serie, la *k-fold*
ordinaria resta valida a patto che gli errori del modello siano incorrelati
{cite}`bergmeir2018note`. Ogni riga contiene infatti i ritardi che le servono,
e se gli errori sono bianchi il resto della serie non le aggiunge alcuna
informazione. Se invece il modello è troppo povero e i suoi errori restano
correlati, la *k-fold* sottostima l'errore in modo sistematico. La teoria che
la giustifica, inoltre, presuppone una serie stazionaria. Con feature che usano
informazione esterna alla riga, con serie non stazionarie o con residui che
nessuno ha controllato, che sono i casi più comuni, vale la regola temporale.

`````

## Validazione temporale: lo split cronologico

Il rimedio è semplice da enunciare: rispettare l'ordine del tempo,
addestrando il modello sul passato e verificandolo sul futuro, mai il contrario.
Un solo taglio, però, non basta, perché produce una sola stima dell'errore,
misurata su pochi giorni: se in quei giorni è accaduto un fatto insolito (una
nevicata, uno sciopero), la stima descrive la nevicata e non il modello. [Si
taglia allora la serie in molti punti diversi e si fa la media delle stime
ottenute]{.pt-matita}. Questa procedura è il backtesting, che si incontra
anche con altri due nomi, **walk-forward** e valutazione su **origine
mobile** {cite}`hyndman2021forecasting`.

`````{tab} Elementare

Ripeti più volte la stessa prova onesta (alleni sul prima, verifichi sul dopo),
spostando ogni volta il confine in avanti, e lo puoi fare in due modi.

Con la **finestra espansa** (*expanding*) usi ogni volta tutto il passato
disponibile, che si allunga a ogni prova: prima usi i primi due mesi per
prevedere il terzo, poi i primi tre per prevedere il quarto, e così via. È
ciò che accade a uno storico: più anni studia, più contesto ha a disposizione.

Con la **finestra scorrevole** (*rolling*) usi invece una finestra di lunghezza
fissa che si sposta in avanti: sempre, per esempio, gli ultimi dodici mesi.
Questa scelta è utile quando il passato troppo lontano non è più
rappresentativo, come le abitudini d'acquisto di dieci anni fa, che dicono poco
su quelle di oggi.

In entrambi i casi il tratto di prova (il *test*) sta sempre a destra di quello
di allenamento (il *train*), cioè nel futuro, come mostra la
{numref}`fig-walk-forward-validazione`. Se il modello ha delle manopole da
regolare, anche quelle si regolano a ogni prova guardando soltanto il prima:
regolarle una volta per tutte sull'intera serie vorrebbe dire aver già guardato
il dopo.

`````

`````{tab} Superiore

Sia data la serie $y_1, \dots, y_n$. Usiamo la lettera $y$ e non $x$ perché la
serie diventa il *target* di un problema supervisionato, e le previsioni si
scrivono $\hat{y}$, come nel resto del libro; nelle altre sezioni del capitolo
la serie resta $x_t$. Fissati un training minimo e un orizzonte $h$, il
walk-forward produce una sequenza di coppie $(\text{train}, \text{test})$ in cui
il blocco di test cade sempre dopo il blocco di train. Nella variante espansa
l’$i$-esima iterazione addestra su $y_1, \dots, y_{t_i}$ e valuta su
$y_{t_i+1}, \dots, y_{t_i+h}$, con $t_i$ crescente; nella variante scorrevole
il training è $y_{t_i-v+1}, \dots, y_{t_i}$, con ampiezza $v$ costante.
L'errore finale è la media degli errori sui blocchi di test, e la
{numref}`fig-walk-forward-validazione` mostra le due varianti una sopra
l'altra. Rispetto al singolo split train/test, questa procedura usa come banco
di prova più segmenti futuri e riduce così la varianza della stima, senza mai
violare l'ordine temporale {cite}`hyndman2021forecasting`.

Anche la scelta degli iperparametri (gli ordini di un ARIMA, l'ampiezza di una
finestra mobile, il numero di armoniche di Fourier) usa i dati, e va quindi
fatta all'interno dello schema. A ogni origine $t_i$ gli iperparametri si
scelgono sul solo training $y_1, \dots, y_{t_i}$, con un walk-forward interno a
quel training, e il modello scelto si valuta sul blocco di test che segue. È la
versione temporale della *nested cross-validation* della {doc}`sezione sugli
iperparametri </MachineLearning/iperparametri>`, di cui condivide il costo: il
numero di stime è il prodotto fra il numero di origini, quello dei tagli
interni e quello dei candidati, più una stima finale per ogni origine. Per
questo in pratica si riduce la griglia, o si ripete la scelta soltanto ogni $s$
origini. Scegliere gli iperparametri sull'intera serie e poi misurare l'errore
sulla stessa serie è la forma di leakage che la sezione sui modelli classici ha
anticipato a proposito degli ordini $p$ e $q$.

`````

```{figure} ../figures/origine-mobile.svg
:name: fig-walk-forward-validazione
:alt: Tre barre del tempo sulla stessa serie. In alto la k-fold mescolata: i blocchi di test terracotta sono sparsi ovunque, anche prima dei dati di addestramento teal. Sotto la validazione a origine mobile, a finestra espansa e a finestra scorrevole: il training avanza da sinistra e il blocco di test gli sta sempre subito a destra, cioè nel futuro.
:width: 100%

In alto la k-fold mescolata: i blocchi di prova sono sparsi fra quelli di
addestramento, e il modello si allena su ciò che dovrà prevedere. In basso
l'origine mobile: il confine avanza di taglio in taglio e il test resta sempre
dopo il training, sia con la finestra espansa sia con quella scorrevole.
```

## Misurare l'errore: dalle metriche note alle metriche scalate

Stabilito lo schema di validazione, resta la domanda che la {doc}`sezione sulle
metriche </MachineLearning/metriche>` si poneva per i modelli tabellari: *con
quale numero* si giudica una previsione? Il MAE e l'RMSE, già incontrati per la
regressione, restano le misure di base, e si distinguono soltanto per il modo
in cui trattano gli errori grandi.

Il MAE (errore assoluto medio) è la media dei valori assoluti degli errori, e
si esprime nella stessa unità della serie. Poiché conta soltanto l'ampiezza
dell'errore, un giorno sbagliato di tre gradi in eccesso e uno sbagliato di tre
in difetto pesano allo stesso modo.

L’RMSE (la radice dell'errore quadratico medio, già incontrata con il Netflix
Prize nel {doc}`capitolo sui sistemi di raccomandazione
</SistemiRaccomandazione/overview>`) eleva gli errori al quadrato prima di
farne la media, e così dà più peso a quelli grandi: un errore di otto
contribuisce con sessantaquattro, un errore di due con quattro, sedici
volte di meno.

Consideriamo due modelli che il MAE giudica equivalenti: il primo sbaglia di
due gradi in tutti e quattro i giorni, il secondo prevede esattamente tre
giorni e sbaglia di otto gradi il quarto. Il MAE vale due per entrambi.
L'RMSE vale invece $\sqrt{(4+4+4+4)/4} = \sqrt{4} = 2$ per il
primo e $\sqrt{(0+0+0+64)/4} = \sqrt{16} = 4$ per il secondo, cioè il doppio,
perché l'errore grande di quel giorno non è compensato dai tre giorni senza
errore.

Entrambe le misure, però, dipendono dall'unità di misura della serie: un MAE di
500 è ottimo per un PIL espresso in milioni di euro e disastroso per la
temperatura. Per confrontare serie diverse servono quindi misure che non
dipendano dall'unità.

`````{tab} Elementare

Il primo tentativo è misurare l'errore in percentuale: sbagliare di 500 su 50
000 è l’1%, su 500 è il 100%. Questa misura è la **MAPE**, l'errore percentuale
assoluto medio. È facile da spiegare, ma ha tre difetti seri, e il primo si
vede sulla temperatura: una percentuale ha senso solo se lo zero della scala è
uno zero vero, e nei gradi Celsius non lo è, per cui lo stesso errore di un
grado vale il 5% a venti gradi e il 50% a due.

Gli altri due difetti riguardano la formula. Il secondo è la divisione per
zero: se il valore vero è zero (un giorno senza vendite), la metrica non è
definita. Il terzo è l'asimmetria: prevedere troppo alto e prevedere troppo
basso non pesano allo stesso modo. Se il valore vero è 100 e prevedi 0, hai
sbagliato del 100%, il massimo possibile per difetto, perché sotto lo zero non
si va; se prevedi 1000, hai sbagliato del 900%, e per eccesso non c'è alcun
limite. Gli errori per eccesso possono quindi pesare molto di più, e alla lunga
la metrica favorisce i modelli che prevedono valori troppo bassi.

Il metodo che funziona è un altro: invece di considerare l'errore in sé, si
guarda quante volte è più grande dell'errore di qualcuno che non fa niente di
intelligente. Se il tuo modello sbaglia in media di 4 gradi e chi si limita a
copiare il valore del giorno prima sbaglia di 8, il tuo numero è
$4/8 = 0{,}5$. Questa misura è la **MASE**, sigla inglese per «errore assoluto
medio scalato», e *scalato* vuol dire questo: diviso per l'errore di
qualcun altro, che fa da metro. Se viene 1 sbagli quanto lui, se viene $0{,}5$
sbagli la metà, se viene 2 il doppio, e il risultato è un numero solo, senza
unità di misura. Perché il metro esista, però, la serie deve variare: su una
serie che si ripete sempre identica chi copia non sbaglia mai, il suo errore è
zero, e per zero non si può dividere.

La MASE si può usare male in due modi. Il primo è non dire chi si è preso come
termine di paragone: chi copia può copiare il valore di ieri oppure, se la
serie ha un ritmo settimanale, quello dello stesso giorno della settimana
precedente, e nei due casi il numero che si ottiene è diverso.

Il secondo è leggerla come una gara alla pari, mentre non lo è. L'errore di chi
copia si misura una volta sola, prima che la prova cominci, sulla strada già
percorsa, cioè quella su cui ti sei allenato, e ogni volta gli si chiede
soltanto il giorno dopo. Tu invece corri sui giorni nuovi, e magari ne stai
prevedendo dodici in una volta ({numref}`fig-mase-non-duello`). [Nel conto di
prima, gli 8 gradi di chi copia fanno da metro e non da avversario]{.pt-matita}:
servono a trasformare i tuoi 4 gradi in quel $0{,}5$, che non ha più unità di
misura.

Misurare chi copia sulla strada già percorsa è anche la scelta di chi ha
proposto la MASE, Rob Hyndman e Anne Koehler, e ha una ragione. La strada già
percorsa comprende sempre molti giorni, e il metro si annulla solo se tutta la
storia è identica. Sui giorni di prova, invece, se gli si chiede una previsione
sola, chi copia fa un errore solo, magari zero, e per zero non si può dividere.
Poiché le due prove sono così diverse, sbagliare quanto chi copia non vuol dire
pareggiare con lui: su dodici giorni avanti, dove prevedere è di solito più
difficile, è un ottimo risultato; su un giorno solo sarebbe mediocre.

`````

`````{tab} Superiore

Consideriamo un blocco di test di $h$ punti, con valori veri $y_t$ e previsioni
$\hat{y}_t$. Il MAE e l'RMSE sono:

$$
\text{MAE} = \frac{1}{h}\sum_{t=1}^{h}\lvert y_t-\hat{y}_t\rvert,
\qquad
\text{RMSE} = \sqrt{\frac{1}{h}\sum_{t=1}^{h}\bigl(y_t-\hat{y}_t\bigr)^2}.
$$

L'errore percentuale assoluto medio e la sua versione detta «simmetrica» sono

$$
\text{MAPE} = \frac{100}{h}\sum_{t=1}^{h}\frac{\lvert y_t-\hat{y}_t\rvert}{\lvert y_t\rvert},
\qquad
\text{sMAPE} = \frac{100}{h}\sum_{t=1}^{h}
\frac{\lvert y_t-\hat{y}_t\rvert}{(\lvert y_t\rvert+\lvert\hat{y}_t\rvert)/2}.
$$

La MAPE non è definita per $y_t=0$ ed è asimmetrica: per serie e previsioni non
negative la sottostima ($\hat{y}_t<y_t$) è limitata al $100\%$, mentre la
sovrastima non ha limite, e di conseguenza la metrica favorisce chi
sottoprevede.

La sMAPE pone al denominatore la media dei due valori e, come suggerisce il
nome, dovrebbe correggere l'asimmetria. In realtà la rovescia, perché a parità
di errore assoluto penalizza di più chi sottoprevede: con $y=100$ e uno scarto
di $50$ vale il $66{,}7\%$ per difetto contro il $40\%$ per eccesso, e il
divario cresce con l'errore. Nella definizione adottata, con i valori assoluti
al denominatore, ha in più un limite superiore del $200\%$, che la MAPE non
ha, e resta indefinita quando $y_t = \hat y_t = 0$, che è il caso delle serie
intermittenti per le quali la si cercava. Hyndman e Koehler la definiscono
invece senza quei valori assoluti, e osservano che inserirli sarebbe più
naturale ma non corrisponde all'uso corrente. La loro versione non ha il limite
superiore, ma può assumere valori negativi, e smette così di essere un errore
percentuale. Gli stessi autori ne sconsigliano l'uso, e i difetti su cui
fondano il giudizio, l'asimmetria e la divisione per valori vicini a zero,
valgono per entrambe le forme {cite}`hyndman2006another`.

La MASE (*Mean Absolute Scaled Error*) è stata proposta da Rob Hyndman e Anne
Koehler nel 2006 {cite}`hyndman2006another` con il passo fisso a uno, e
generalizzata al passo stagionale da Hyndman e Athanasopoulos
{cite}`hyndman2021forecasting`. Scala l'errore del modello dividendolo per
l'errore *in-sample* del naive calcolato sul training:

$$
\text{MASE} =
\frac{\dfrac{1}{h}\sum_{j=1}^{h}\lvert e_j\rvert}
{\dfrac{1}{n-m}\sum_{t=m+1}^{n}\lvert y^{\text{tr}}_t-y^{\text{tr}}_{t-m}\rvert}.
$$

I due simboli indicano oggetti diversi, e confonderli è l'errore più frequente:
$e_j$ sono gli $h$ errori del modello sul blocco di test, mentre
$y^{\text{tr}}$ è la serie di training, di lunghezza $n$. Il denominatore,
quindi, non si calcola mai sul test. Il passo $m$ è il periodo stagionale: vale
$1$ su una serie senza stagionalità, e va posto pari al periodo su una serie
stagionale {cite}`hyndman2021forecasting`. Altrimenti al denominatore compare
un predittore che su quella serie sbaglia molto più del dovuto, e ogni modello
appare migliore di quanto sia.

Poiché è un rapporto fra errori espressi nella stessa unità, la MASE è
adimensionale e confrontabile fra serie diverse. Non ha nemmeno problemi con
gli zeri, purché la serie di training non si ripeta identica a passo $m$. Non
basta che la serie non sia costante: su una serie perfettamente periodica di
periodo $m$ il denominatore è comunque zero, e sono proprio le serie con un
periodo quelle su cui si usa la MASE stagionale.

Il valore della MASE va però interpretato per esteso, perché la formulazione
breve («sotto 1 batte il naive») è all'origine di un equivoco. Un valore
inferiore a $1$ vuol dire che l'errore del modello è minore di quello commesso,
a un passo di stagione e sui dati di addestramento, dal predittore che copia il
ciclo precedente. [Il denominatore è quindi un fattore di scala, che serve a
togliere l'unità di misura della serie, e non un avversario da
battere]{.pt-matita}. Un modello con MASE $0{,}9$ su un orizzonte di dodici
passi non ha battuto nessuno alla pari: ha sbagliato il 90% di quanto sbaglia
il naive a un passo, un risultato che su dodici passi, se l'errore del naive
cresce con l'orizzonte, è ottimo e su un passo sarebbe mediocre. Per un
confronto diretto, il naive va valutato sullo stesso test e sullo stesso
orizzonte, come si fa con le linee di base ingenue.

Su più serie, infine, serve una regola di aggregazione. La competizione M4
usava l'OWA (*overall weighted average*), definita come la media di sMAPE e
MASE, ciascuna divisa per il valore ottenuto da un metodo di riferimento
sull'insieme delle serie (il Naive 2, un naive applicato alla serie
destagionalizzata), in modo che $1$ significhi «pari al riferimento»
{cite}`makridakis2020m4`.

Quando la previsione non è un singolo numero ma una distribuzione (un
intervallo, o un insieme di quantili), l'errore si misura con la **pinball
loss** (o *quantile loss*). Per il quantile di livello $\tau\in(0,1)$, con
previsione $\hat{y}_\tau$ e valore vero $y$, la perdita è

$$
\ell_\tau(y,\hat{y}_\tau) =
\begin{cases}
\tau\,(y-\hat{y}_\tau) & \text{se } y \ge \hat{y}_\tau,\\[4pt]
(1-\tau)\,(\hat{y}_\tau-y) & \text{se } y < \hat{y}_\tau.
\end{cases}
$$

Qui $\tau$ è il livello del quantile (per esempio $0{,}9$ per il novantesimo
percentile). La formula penalizza in modo asimmetrico i casi in cui il valore
vero sta sopra la previsione e quelli in cui sta sotto, e questa asimmetria
spinge $\hat{y}_\tau$ verso il vero quantile $\tau$-esimo della distribuzione.
Mediata su livelli sempre più fitti, la pinball loss tende, a meno di un
fattore due, a un punteggio proprio per l'intera previsione probabilistica, il
CRPS (*Continuous Ranked Probability Score*) {cite}`hyndman2021forecasting`.

In molte formulazioni i due rami sono moltiplicati per un fattore due, che
nella definizione data qui manca: ometterlo è soltanto una convenzione. Hyndman
e Athanasopoulos lo mantengono, e osservano che spesso lo si omette.
Raddoppiare ogni perdita non sposta il minimo né cambia l'ordine fra due
modelli, ma raddoppia i valori, per cui due punteggi si possono confrontare
solo se sono calcolati con la stessa forma.

Essere un punteggio proprio vuol dire che, in media, il valore minimo lo
ottiene chi dichiara la distribuzione vera: per questo la pinball loss è adatta
come funzione di costo in addestramento e come criterio di confronto
complessivo. Non misura però la calibrazione da sola: premia insieme la
calibrazione (la banda contiene la quota di casi che dichiara) e la **finezza**
(*sharpness*: la banda è stretta), e non sa dire quale delle due manchi. Lo
mostra un calcolo su una gaussiana vera: tre previsori indovinano tutti la
mediana e dichiarano larghezze diverse, delle quali una sola è giusta, e la
perdita è mediata sui nove decili.

```python
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

# La pinball loss è scritta qui senza il fattore due davanti ai due rami.
def pinball(y, q, tau):
    return tau * (y - q) if y >= q else (1 - tau) * (q - y)

livelli = np.round(np.arange(0.1, 0.91, 0.1), 2)   # i nove decili

def punteggio(larghezza):
    """Pinball media contro una N(0,1) vera, per chi dichiara quella larghezza."""
    perdite = []
    for tau in livelli:
        q = larghezza * norm.ppf(tau)       # il quantile che il modello dichiara
        peso = lambda y: pinball(y, q, tau) * norm.pdf(y)
        perdite.append(quad(peso, -12, q)[0] + quad(peso, q, 12)[0])
    return np.mean(perdite)

def copertura(larghezza):
    """Quanto copre davvero la banda fra il decimo e il novantesimo dichiarati."""
    z = larghezza * norm.ppf(0.9)
    return norm.cdf(z) - norm.cdf(-z)

print("larghezza dichiarata   pinball (nove decili)   banda «all'80%»")
for larghezza, come in [(0.5, "metà di quella vera"),
                        (1.0, "quella vera        "),
                        (2.0, "il doppio          ")]:
    print(f"  {come}          {punteggio(larghezza):.3f}"
          f"                {copertura(larghezza):.0%}")
```

```text
larghezza dichiarata   pinball (nove decili)   banda «all'80%»
  metà di quella vera          0.329                48%
  quella vera                  0.309                80%
  il doppio                    0.356                99%
```

Il punteggio ordina i tre previsori, e il minimo spetta al modello calibrato,
come ci si aspetta da un punteggio proprio. Non dice però che chi dichiara metà
della larghezza vera sta sottostimando l'incertezza, né che chi la dichiara
doppia sta rinunciando senza motivo alla finezza.

Il principio di riferimento, formulato da Gneiting, Balabdaoui e Raftery
{cite}`gneiting2007probabilistic`, è «massimizzare la finezza sotto vincolo di
calibrazione», e la calibrazione si controlla a parte: si conta quante volte
il valore osservato cade dentro la banda all’80% e si verifica che la frequenza
sia dell’80%. Lo schema con cui si esegue questo conteggio è il walk-forward.

`````

La {numref}`fig-mase-non-duello` mette sulla stessa linea del tempo i due errori
che la MASE confronta: il modello parte dove finisce la storia e copre tutto
l'orizzonte in una volta, mentre chi copia resta prima del confine e avanza di
un passo alla volta.

```{figure} ../figures/mase-non-e-un-duello.svg
:name: fig-mase-non-duello
:alt: "Schema di che cosa mette a confronto la MASE. Una linea del tempo è divisa da una riga verticale tratteggiata: a sinistra la storia su cui il modello si è addestrato, a destra il blocco di prova. Sopra, il modello: una sola freccia lunga parte dalla riga e attraversa tutto il blocco di prova, dodici passi in un colpo solo, e i suoi errori formano il numeratore. Sotto, chi copia: una fila fitta di frecce cortissime, una per ogni giorno della storia già percorsa, tutte a sinistra della riga: sono 18, contro i dodici passi del modello, e i loro errori formano il denominatore. I due non corrono né sullo stesso tratto né sullo stesso orizzonte, e chi copia compie molti più passi."
:width: 92%

Che cosa mette a confronto la MASE. Sopra il numeratore: gli errori del
modello sul blocco di prova e sull'orizzonte intero. Sotto il denominatore:
gli errori di chi copia sulla storia già percorsa, un passo alla volta e per
tutta la sua lunghezza, quindi molte più volte. I due errori sono misurati su
tratti diversi, a orizzonti diversi e per un numero diverso di passi: il loro
rapporto è quindi una scala di misura, e non il verdetto di un confronto.
```

## Le linee di base che bisogna sempre battere

Prima di considerare riuscito un modello, per esempio una rete neurale, lo si
confronta con avversari volutamente banali, e [se non li supera, il modello non
serve]{.pt-matita}. È l'idea di linea di base incontrata con gli {doc}`alberi
decisionali e metodi ensemble </MachineLearning/alberi-ensemble>`: un termine
di paragone semplice, che un modello più elaborato deve battere. Anche le serie
temporali hanno le loro linee di base.

Le linee di base classiche sono quattro {cite}`hyndman2021forecasting`. La
prima è già nota: rispondere sempre con la media di tutti i valori osservati.
È molto simile alla linea piatta contro cui la sezione sui modelli classici ha
misurato l'MA(2), con una differenza: là la linea era la costante che l'ARIMA
stima nel modello, qui è la media dei dati osservati. Le altre tre si scrivono
con pochi simboli, gli stessi del resto del capitolo tranne la lettera della
serie, che qui è $y$ e non $x$. Il simbolo $y_t$ indica il valore osservato
all'istante $t$, e $T$ l'ultimo istante osservato, cioè
l'origine da cui si guarda avanti. Il cappello di $\hat{y}$ indica un valore
«previsto» invece che «osservato». La lettera $h$ indica quanti passi avanti
si guarda, ed è l'orizzonte della previsione, mentre $m$ è la lunghezza del
ciclo stagionale (7 per una settimana, 12 per un anno di mesi).

- **Naive**, cioè ingenuo: la previsione per ogni istante futuro è l’ultimo
  valore osservato, $\hat{y}_{T+h}=y_T$. Sembra una rinuncia a prevedere, ma su
  una passeggiata aleatoria, che a ogni passo compie un salto casuale, è la
  previsione migliore possibile. In una serie di questo tipo ogni scossa
  sposta il livello in modo permanente, perché il passo successivo riparte dal
  punto in cui la scossa ha portato la serie. Tutto ciò che è accaduto fino a
  oggi è quindi già contenuto nel valore di oggi, e ciò che verrà dipende da
  salti casuali non ancora avvenuti, a media zero. Ne segue che il valore
  atteso del futuro, dato il passato, è il valore di oggi,
  $\mathbb{E}[y_{T+h} \mid y_1, \dots, y_T] = y_T$ a ogni orizzonte, e nessun
  modello fa meglio in media. In prima approssimazione, i prezzi finanziari si
  comportano così. Il risultato vale solo finché non c'è anche una deriva
  che spinge la serie in una direzione: in quel caso il metodo giusto è il
  drift, l'ultimo dell'elenco.
- **Naive stagionale**: la previsione ripete il valore dello stesso istante
  del periodo precedente, e le vendite previste per questo dicembre sono
  quelle dello scorso dicembre. Quando l'orizzonte supera un ciclo intero,
  però, «lo stesso istante del periodo precedente» cade a sua volta nel futuro,
  e non è ancora stato osservato; in quel caso si ricopia sempre l'ultimo ciclo
  *osservato*. Supponiamo di essere a dicembre e di voler prevedere quindici
  mesi avanti, cioè il marzo dell'anno dopo il prossimo. Il marzo dell'anno
  prossimo non è ancora arrivato, e l'ultimo marzo osservato è quello di nove
  mesi fa: la previsione ricopia quello. In formula la regola è
  $\hat{y}_{T+h}=y_{T+h-m(k+1)}$, dove $k = \lfloor (h-1)/m \rfloor$ conta i
  cicli interi che si chiudono *prima* dell'istante da prevedere (le due
  parentesi con il solo tratto inferiore indicano l'arrotondamento per
  difetto). Nell'esempio $m = 12$, $k = \lfloor 14/12 \rfloor = 1$, e l'indice
  dell'osservazione da ricopiare è $T + 15 - 12\cdot 2 = T - 9$. Con $h = m$,
  un ciclo esatto avanti, $k$ vale zero, e lo stesso mese dell'anno
  precedente è anche l'ultimo osservato. Il calcolo degli indici è lo stesso
  del metodo Holt-Winters della sezione sui modelli classici. Questa linea di
  base va battuta ogni volta che la serie ha una stagionalità.
- **Drift**, cioè deriva: come il naive, ma con l'aggiunta di una retta di
  tendenza tracciata fra i due estremi della serie,
  $\hat{y}_{T+h}=y_T+h\cdot\frac{y_T-y_1}{T-1}$. La frazione è l'aumento medio
  per passo: la crescita della serie dal primo all'ultimo punto, divisa per
  il numero di passi impiegati; moltiplicandola per $h$ si prolunga in avanti
  il segmento che unisce il primo e l'ultimo punto. Se la serie è partita da
  10, adesso vale 40 e fra il primo e l'ultimo punto sono passati 30 giorni,
  la serie cresce di $30/30 = 1$ al giorno, e la previsione per il giorno che
  cade fra una settimana è $40 + 7 = 47$.

Disegnate sulla stessa serie, le quattro linee di base hanno quattro forme
diverse, più facili da ricordare delle formule ({numref}`fig-linee-di-base`):
una retta orizzontale a metà altezza, una retta orizzontale all'altezza
dell'ultimo valore, l'ultimo ciclo ricopiato in avanti e una retta che
prolunga la salita. La serie è quella dell'esempio del naive stagionale, che
finisce a dicembre, con una previsione a quindici mesi. L'arco nella figura
mostra anche l'errore che il procedimento evita: oltre l'anno si ricopia
sempre l'ultimo ciclo osservato, e non l'anno immediatamente precedente a
quello da prevedere, che non è ancora accaduto.

```{figure} ../figures/linee-di-base.svg
:name: fig-linee-di-base
:alt: "Un grafico a linee. A sinistra la serie osservata, 36 mesi che salgono lentamente con un'onda annuale che ha la punta a dicembre; una riga verticale segna l'ultimo mese osservato, un dicembre. A destra della riga, 15 mesi di previsione, con le quattro linee di base sovrapposte alla stessa scala: grigia e piatta a mezz'altezza la media di tutta la serie, ocra e piatta all'altezza dell'ultimo valore il naive, teal e ondulata il naive stagionale, che ricopia in avanti i mesi dell'ultimo anno osservato, e terracotta in salita il drift, che prolunga la retta fra il primo e l'ultimo punto. Un arco collega il marzo osservato, nove mesi prima dell'ultimo, al marzo previsto quindici mesi dopo: è il valore che il naive stagionale copia, e la ragione per cui oltre un ciclo intero si ricicla sempre l'ultimo anno osservato invece di un anno che non è ancora accaduto."
:width: 100%

Le quattro linee di base sulla stessa serie. A sinistra i tre anni osservati, a
destra i quindici mesi previsti da ciascuna. Nessuna delle quattro usa i dati
in modo più elaborato di così, e per questo superarle tutte e quattro è il
minimo che si chieda a un modello, a meno che la serie non sia una passeggiata
aleatoria, sulla quale chi copia l'ultimo valore non si può battere.
```

Valutare le linee di base accanto al modello che si sviluppa è il modo più
diretto per accorgersi che un modello complicato sta imitando, e per giunta
peggio, ciò che una sola riga di codice farebbe.

## Perché le bande di previsione escono spesso troppo strette

Una previsione che indica una forbice di valori («domani fra 22 e 26
gradi»), detta **intervallo di previsione** (*prediction interval*), tende a
dichiararla più stretta di quanto sarebbe corretto. Prima ancora che una
teoria, è un'osservazione che si trova nei manuali: come la maggior parte degli
intervalli di previsione, quelli di un ARIMA sono di solito troppo stretti. Il
loro calcolo, infatti, tiene conto soltanto della variabilità delle scosse, e
tratta come certi i parametri stimati, l'ordine del modello scelto e la
persistenza nel futuro delle regolarità del passato
{cite}`hyndman2021forecasting`. La
questione era rimasta in sospeso nell’{doc}`apertura del capitolo
</SerieTemporali/overview>`, là dove si afferma che una previsione seria porta
con sé la propria incertezza, e ora la si può affrontare con gli strumenti
della validazione.

Una forbice esprime una promessa precisa, che si può controllare. Quando un
modello dice «fra 22 e 26, all’80%», afferma che, se la stessa previsione si
ripetesse mille volte, il valore vero cadrebbe al suo interno circa ottocento
volte. Questa promessa è il risultato di un calcolo, e il calcolo si basa su
alcune ipotesi. Due di esse si possono esaminare da vicino con un esperimento:
che i parametri siano noti anziché stimati, e che gli scarti seguano la
gaussiana della {doc}`sezione su probabilità e statistica
</Matematica/probabilita-statistica>`. Nessuna delle due ipotesi è vera, e gli
errori che producono non vanno nello stesso verso.

`````{tab} Elementare

Comincia dalla prima ipotesi. Per dire «fra 22 e 26» il modello usa alcuni
numeri suoi, ad esempio quanto il valore di ieri pesa su quello di oggi e
quanto di solito le giornate si discostano dalla previsione. Quei numeri non
glieli ha dati nessuno: li ha ricavati dalla stessa storia che sta guardando, e
avrebbe potuto ricavarli un po’ diversi. Eppure il calcolo della forbice li
tratta come se fossero esatti. È un'incertezza reale, che nessuno considera, e
per questo la forbice esce in media più stretta del dovuto, tanto più quanto
più la storia è corta e quanto più in là si guarda.

La seconda ipotesi è più curiosa, perché il suo errore non va sempre nello
stesso verso. Prendi due fenomeni che nel complesso si agitano allo stesso
modo, ma uno dei quali ogni tanto fa un salto enorme. Nel bilancio
dell'agitazione quei pochi salti enormi pesano moltissimo, per la stessa
ragione vista con l'RMSE: il bilancio somma i quadrati, e il quadrato di otto è
sessantaquattro. Siccome il bilancio totale deve restare lo stesso, tutti gli
altri giorni devono essere più tranquilli. Così i valori si addensano attorno
al centro, qualcuno finisce lontanissimo, e a diradarsi sono i valori
intermedi.

Adesso conta quanti valori cadono dentro la forbice: il risultato è il
contrario di quello che ci si aspetterebbe. Con il fenomeno tranquillo, una
forbice che promette otto casi su dieci ne raccoglie, appunto, otto su dieci.
Con il fenomeno che fa i salti, la stessa forbice copre la zona in cui i valori
si sono addensati, e ne raccoglie di più: più di otto e mezzo su dieci. Una
forbice larghissima, che promette novantanove casi su cento, arriva invece
quasi fino ai valori più lontani dal centro, e i pochi salti enormi cadono
oltre il suo bordo: i casi raccolti sono meno di novantanove.

Ora metti insieme le due ipotesi. Sulle forbici strette, quelle che si usano
tutti i giorni, i due errori agiscono in versi opposti: il primo restringe la
forbice, il secondo la allarga, e quale dei due prevalga dipende da quanto è
corta la storia, da quanto in là si guarda e da quanto sono rari e grandi i
salti. Chi promette di coprire quasi tutto ha invece contro tutti e due gli
errori. Ci sono poi errori che un esperimento costruito su una regola fissata
in partenza non può riprodurre: il modello scelto in modo sbagliato e il futuro
che cambia regole. Questi agiscono quasi sempre nello stesso verso, e per
questo sulle serie vere le forbici escono di solito troppo strette.

`````

`````{tab} Superiore

La prima ipotesi è che i parametri, pur essendo stimati, vengano trattati come
noti: l'intervallo si costruisce con $\hat\phi$ e $\hat\sigma$ al posto di
$\phi$ e $\sigma$. L'incertezza della stima non entra quindi nella varianza di
previsione, che è più piccola di quella corretta, e la copertura effettiva è
inferiore al livello dichiarato {cite}`hyndman2021forecasting`. L'errore ha un
verso solo, e la perdita di copertura cresce al diminuire della lunghezza della
storia, perché i parametri si stimano peggio, e al crescere dell'orizzonte,
perché l'errore sui parametri si accumula a ogni passo.

La seconda ipotesi è che i residui siano gaussiani. I residui delle serie vere
sono invece di solito **leptocurtici** (*leptokurtic*): a parità di varianza
hanno più massa al centro *e* più massa nelle code, mentre le zone intermedie
si diradano. L'effetto sui quantili non ha un verso unico. Consideriamo una $t$
di Student a quattro gradi di libertà, riscalata alla stessa deviazione
standard della gaussiana (è la forma con cui di solito si modellano i
rendimenti finanziari): la banda gaussiana dichiarata all’80% copre l’85,6%, e
quella dichiarata al 99% copre il 97,8%. Si ha quindi sovracopertura sulle
bande strette e sottocopertura su quelle larghe, con il punto di equilibrio
attorno al 95%.

Considerate insieme, le due ipotesi non determinano il segno dell'errore
complessivo. Sulle bande di uso quotidiano agiscono in versi opposti e prevale
quella con l'effetto maggiore, che dipende dalla lunghezza della storia,
dall'orizzonte e dalla pesantezza delle code; sulle bande molto larghe i due
effetti si sommano, e la sottostima è più grave. Per la stessa ragione non
basta allargare la banda di un fattore fisso: la correzione ripara il livello
su cui è stata tarata e sposta l'errore su tutti gli altri. La sottostima che
si osserva di solito sulle serie vere deriva da altre due ipotesi, che nessun
esperimento con la regola nota può violare: che il modello sia quello giusto e
che il futuro segua le regole del passato. Queste agiscono quasi sempre nello
stesso verso.

`````

[Le due ipotesi, quindi, non spingono l'errore nella stessa
direzione]{.pt-matita}, e su una banda di uso quotidiano il segno dell'errore
dipende da quale delle due pesa di più. Chi promette di coprire quasi tutto deve
guardarsi da entrambe, perché sulle bande molto larghe i due errori si
sommano.

Tutto questo si può misurare con la **copertura empirica**
(*empirical coverage*): con il walk-forward si conta quante volte il valore
osservato è caduto dentro la banda, e si confronta la frequenza ottenuta con il
livello dichiarato.

L'esperimento usa la stessa serie della sezione sui modelli classici, in cui il
valore di domani è il 60% di quello di oggi più quattro, più una scossa
casuale. I parametri del modello (il 60%, il quattro e l'ampiezza delle scosse)
si stimano dalla storia con la retta dei minimi quadrati, come in quella
sezione, e la prova si ripete ventimila volte. Le scosse sono gaussiane, oppure
a code pesanti: in questo secondo caso seguono una $t$ di Student a quattro
gradi di libertà riscalata alla stessa varianza, cioè con la stessa agitazione
media ma con salti rari e grandi. La banda si valuta a due livelli, all’80% e
al 99%.

```python
import numpy as np
from scipy.stats import norm, t as student

def copertura(n_storia, orizzonte, stima, code=False, livello=0.80,
              prove=20_000, seme=0):
    """Quante volte il valore vero cade nella banda dichiarata a quel livello.
    Con code=True le scosse sono una t di Student a quattro gradi di libertà,
    riscalata a varianza 1: stessa agitazione media, salti rari e grandi."""
    c, phi, sigma = 4.0, 0.6, 1.0
    z = norm.ppf(0.5 + livello / 2)          # 1.2816 all'80%, 2.5758 al 99%
    rng = np.random.default_rng(seme)

    def scosse():
        if code:
            return sigma * rng.standard_t(4, prove) / np.sqrt(2)
        return rng.normal(0, sigma, prove)

    # una riga per prova: la stessa storia dell'AR(1), rigenerata da capo
    y = np.empty((prove, n_storia))
    y[:, 0] = c / (1 - phi) + rng.normal(0, sigma / np.sqrt(1 - phi**2), prove)
    for t in range(1, n_storia):
        y[:, t] = c + phi * y[:, t - 1] + scosse()
    vero = y[:, -1].copy()
    for _ in range(orizzonte):
        vero = c + phi * vero + scosse()

    if stima:      # i tre numeri si ricavano dalla storia, come nella realtà
        x, b = y[:, :-1], y[:, 1:]
        mx, mb = x.mean(1, keepdims=True), b.mean(1, keepdims=True)
        p = ((x - mx) * (b - mb)).sum(1) / ((x - mx) ** 2).sum(1)
        cc = mb[:, 0] - p * mx[:, 0]
        res = b - (cc[:, None] + p[:, None] * x)
        s = np.sqrt((res ** 2).sum(1) / (n_storia - 3))
    else:          # regalati già giusti: il caso che non esiste in natura
        p, cc, s = (np.full(prove, v) for v in (phi, c, sigma))

    prev = y[:, -1].copy()
    for _ in range(orizzonte):
        prev = cc + p * prev
    var = s ** 2 * sum(p ** (2 * k) for k in range(orizzonte))
    return np.mean(np.abs(vero - prev) <= z * np.sqrt(var))

print("copertura su 20.000 prove                       all'80%    al 99%")
for code, n_storia, orizzonte, stima in [
        (False, 30, 1, False), (False, 30, 5, False), (False, 30, 1, True),
        (False, 100, 1, True), (False, 30, 5, True),
        (True, 30, 1, False), (True, 30, 1, True), (True, 100, 1, True),
        (True, 30, 5, True)]:
    scosse = "a code pesanti" if code else "gaussiane"
    come = "stimati" if stima else "regalati"
    avanti = "1 passo" if orizzonte == 1 else f"{orizzonte} passi"
    a80, a99 = (copertura(n_storia, orizzonte, stima, code, livello)
                for livello in (0.80, 0.99))
    print(f"  {scosse:14s}  {come:8s}  {n_storia:3d} di storia  {avanti:7s}"
          f"   {a80:6.1%}   {a99:6.1%}")

# il conto esatto per le sole code pesanti, a parametri noti e a un passo
for livello in (0.80, 0.99):
    z = norm.ppf(0.5 + livello / 2)
    esatta = 2 * student.cdf(z * np.sqrt(2), 4) - 1
    print(f"code pesanti, banda gaussiana di livello {livello:.0%}: "
          f"copre {esatta:.1%}")
```

```text
copertura su 20.000 prove                       all'80%    al 99%
  gaussiane       regalati   30 di storia  1 passo    80.2%    98.9%
  gaussiane       regalati   30 di storia  5 passi    79.9%    99.0%
  gaussiane       stimati    30 di storia  1 passo    77.7%    97.9%
  gaussiane       stimati   100 di storia  1 passo    79.5%    98.7%
  gaussiane       stimati    30 di storia  5 passi    73.8%    96.8%
  a code pesanti  regalati   30 di storia  1 passo    85.8%    98.0%
  a code pesanti  stimati    30 di storia  1 passo    81.1%    96.7%
  a code pesanti  stimati   100 di storia  1 passo    83.8%    97.3%
  a code pesanti  stimati    30 di storia  5 passi    75.5%    95.3%
code pesanti, banda gaussiana di livello 80%: copre 85.6%
code pesanti, banda gaussiana di livello 99%: copre 97.8%
```

Su ventimila prove il margine d'errore di questi numeri è di circa mezzo punto
all’80% e di un decimo di punto al 99%, quindi contano solo gli scarti più
grandi. Le prime cinque righe hanno scosse gaussiane, e isolano la prima
ipotesi. Se i parametri sono «regalati» al modello già esatti, la banda all’80%
copre l’80%, anche a cinque passi: la promessa è mantenuta. Se invece il
modello li deve stimare dalla storia, la copertura diminuisce, e diminuisce
tanto più quanto più l'orizzonte si allunga e la storia si accorcia: $77{,}7\%$
con trenta osservazioni a un passo, $73{,}8\%$ a cinque passi, quasi l’80% con
cento osservazioni.

Le altre quattro righe hanno scosse a code pesanti. Con i parametri regalati
agisce soltanto la seconda ipotesi: la banda all’80% copre l’$85{,}8\%$ e
quella al 99% il $98{,}0\%$, valori vicini a quelli che il calcolo esatto dà
nelle ultime due righe. Con i parametri stimati agiscono entrambe le ipotesi, e
il verso dell'errore dipende dai numeri: con trenta osservazioni a un passo i
due effetti quasi si compensano ($81{,}1\%$), con cento la banda all’80% copre
più di quanto promette ($83{,}8\%$), a cinque passi meno ($75{,}5\%$). La banda
al 99%, invece, resta sotto il livello dichiarato in tutte le righe con i
parametri stimati, fino al $95{,}3\%$: a quel livello le due ipotesi spingono
nella stessa direzione. Contare la copertura in questo modo è la diagnostica
più semplice della previsione probabilistica, e si aggiunge con poche righe al
walk-forward che si usa già.

## Trasformare il tempo in una tabella

Resta la seconda domanda: come rappresentare il tempo in modo che un modello
tabellare lo possa usare. Buona parte dei modelli che conosciamo (la
regressione, gli alberi decisionali, le reti) non sa nulla del tempo. Questi
modelli richiedono una tabella come quelle della {doc}`sezione
sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`: una riga per ogni caso,
alcune colonne con i dati in ingresso (le feature) e una colonna con la
risposta corretta (il target). Ogni riga deve poter essere letta da
sola, senza sapere che cosa contengono le righe vicine. La costruzione di una
tabella di questo tipo a partire da una serie si chiama **feature engineering
temporale**: una volta costruita la tabella, prevedere il futuro torna a essere
il consueto apprendimento supervisionato, in cui per ogni riga la risposta è
già nota e che sappiamo già risolvere.

`````{tab} Elementare

Scrivi una riga per ogni giorno, la sera, quando le vendite del giorno sono già
note. Nella riga metti un riassunto del passato recente e una domanda sola:
quanto venderò fra una settimana? Il riassunto è fatto di quattro tipi di
mattoni.

I **lag**, o ritardi: i valori di oggi, di ieri, di una settimana fa. Sono la
memoria grezza della serie, e spesso «quanto ho venduto oggi» è già un'ottima
indicazione su quanto venderai nei giorni seguenti.

Le **finestre mobili**: la media e la deviazione degli ultimi 7 o 30 giorni.
La media coglie il livello recente e attenua il rumore; la deviazione
standard, che misura quanto i valori si disperdono attorno alla loro media,
dice quanto la serie si è agitata di recente.

L’**encoding del tempo**, cioè la trasformazione della data in numeri: dal
calendario ricavi il giorno della settimana, il mese e se il giorno è festivo.
Sono le informazioni che spiegano perché il lunedì è diverso dalla domenica, e
agosto da novembre.

I **termini di Fourier**. Per dire al modello in quale punto del ciclo annuale
ci si trova, si potrebbe mettere una colonna per ciascuno dei 365 giorni, con
un $1$ sul giorno giusto e $0$ sugli altri: funziona, ma servono 365 colonne
per un'informazione sola. Esiste un modo più compatto, lo stesso con cui la
{doc}`sezione dal suono alle feature </Audio/dal-suono-alle-feature>`
scomponeva un accordo al pianoforte nelle poche note che lo formano: una curva
che si ripete si descrive con poche onde regolari sovrapposte. Queste onde si
chiamano seno e coseno, salgono e scendono all'infinito sempre uguali a sé
stesse, e due o tre coppie bastano a disegnare quasi ogni stagionalità liscia.
Il nome viene da Joseph Fourier, il matematico che all'inizio dell'Ottocento
mostrò come scomporre in questo modo una curva periodica.

Resta un problema al confine fra i giorni di allenamento e quelli di prova. Per
vederlo, supponi che la prima previsione vera si faccia la sera di un lunedì,
con le vendite del lunedì già note, e riguardi le vendite del lunedì
successivo. Fra le righe di allenamento, quella del lunedì precedente chiede le
vendite di questo lunedì: la sera della previsione sono già note, e la riga
resta. Le sei righe successive, da martedì a domenica, chiedono invece le
vendite di giorni che quella sera non sono ancora arrivati: sono risposte che
nel momento della previsione nessuno conosce, e per questo le sei righe si
eliminano. [Le righe eliminate sono una in meno dei giorni d'anticipo: sei con
una settimana, nessuna se si prevede soltanto il giorno dopo]{.pt-matita}. Si
perdono così pochi esempi, ma il confine fra allenamento e prova resta pulito.
L'operazione si chiama **purga**, e il nome viene dalla finanza. La riga del
lunedì sera, invece, può guardare indietro ai giorni di allenamento per
calcolare le sue medie senza alcun problema, perché quei giorni sono già
passati.

`````

`````{tab} Superiore

Data la serie $y_t$, si costruisce una matrice di progetto $\mathbf{X}$ in cui
la riga all'istante $t$ contiene l'informazione disponibile fino a $t$
compreso, cioè quella nota quando la previsione viene emessa, e mai
informazione successiva, che reintrodurrebbe il leakage. Le colonne sono:

- Lag: $y_t, y_{t-1}, \dots, y_{t-p+1}$, gli ultimi $p$ valori osservati.
- Finestre mobili di ampiezza $w$: media
  $\frac{1}{w}\sum_{i=0}^{w-1} y_{t-i}$, deviazione standard, minimo, massimo.
- Variabili di calendario: giorno della settimana, mese, indicatori di
  festività, di solito in codifica *one-hot*.
- Termini di Fourier per una stagionalità di periodo $m$: per $k=1,\dots,K$ si
  aggiungono le colonne $\sin\!\bigl(\tfrac{2\pi k t}{m}\bigr)$ e
  $\cos\!\bigl(\tfrac{2\pi k t}{m}\bigr)$. Poche armoniche ($K$ piccolo)
  bastano a rappresentare stagionalità lisce con pochi regressori, al posto
  delle $m-1$ dummy stagionali {cite}`hyndman2021forecasting`.

Il bersaglio (*target*) della riga $t$ è $y_{t+h}$, per l'orizzonte $h$
desiderato. Con questa costruzione qualunque regressore tabellare (dai modelli
lineari al gradient boosting) diventa un modello di forecasting.

Il divieto di usare il futuro vale anche per le trasformazioni: media,
deviazione, minimo e massimo usati per scalare le colonne vanno stimati sul
solo training di quella iterazione e poi applicati al test, mai calcolati
sull'intera serie. Uno `StandardScaler` applicato prima dello split commette lo
stesso errore dell'analista quantitativo che calcolava una variabile sulla
media dell'intero periodo.

Vicino al bordo, poi, il taglio fra training e test può violare da solo la
regola «netta» del confine temporale. Se si costruisce la tabella
sull'intera serie e poi si separano train e test in base all'istante $t$ delle
righe, le ultime righe di training hanno un bersaglio $y_{t+h}$ che cade oltre
l'ultimo istante noto alla prima riga di test. Queste righe si eliminano, e
l'operazione si chiama **purga**, un nome preso dal capitolo settimo di
*Advances in Financial Machine Learning* di Marcos López de Prado
{cite}`lopezdeprado2018advances`, dedicato appunto alla cross-validation in
finanza.

Il numero di righe da eliminare discende dalla regola stessa. La prima riga di
test, all'istante $t_0$, usa osservazioni fino a $y_{t_0}$, che è quanto il
previsore sa quando emette la previsione. Una riga di training all'istante $t <
t_0$ è lecita se il suo bersaglio era già noto in quel momento, cioè se $t + h
\le t_0$; ne segue che [le righe da eliminare in fondo al training sono
$h-1$]{.pt-matita}, da $t_0-h+1$ a $t_0-1$: nessuna per $h=1$, sei con un
orizzonte di una settimana. In `scikit-learn` questo numero corrisponde al
parametro `gap` di `TimeSeriesSplit`, da porre uguale a $h-1$. Il numero
dipende dall'ultimo valore che la riga legge: con la convenzione, anch'essa
diffusa, in cui la riga $t$ legge fino a $y_{t-1}$, le righe da eliminare
diventano $h$, e chi cambia convenzione deve rifare il calcolo.

Ritardi e finestre mobili non aumentano il numero di righe da eliminare. Che
una riga di training abbia per bersaglio un valore che la prima riga di test
legge fra le sue feature non è una fuga di informazione, perché al momento
della previsione quel valore è già osservato, e in produzione il modello lo
avrebbe a disposizione allo stesso modo. Eliminare anche quelle righe
scarterebbe dati leciti e renderebbe la stima pessimista invece che corretta. È
anche il criterio di López de Prado, per il quale l'etichetta di una riga
occupa l'intervallo che va dall'istante della riga al suo bersaglio: si purgano
le righe di training il cui intervallo si sovrappone a quello di una riga di
test. Nella funzione che nel suo libro applica questa definizione
(`getTrainTimes`), però, gli estremi degli intervalli sono compresi: anche la
riga $t_0-h$, il cui bersaglio cade proprio in $t_0$, risulta sovrapposta, e le
righe eliminate diventano $h$, una più del necessario. La classe `PurgedKFold`
dello stesso capitolo, invece, quella riga la mantiene, e ne elimina $h-1$.

L'effetto di mantenere le righe da purgare dipende dalla lunghezza del
training: sei righe sono una frazione trascurabile di un training di qualche
migliaio di righe, e una frazione consistente di uno di qualche decina.
L'ottimismo della stima diventa quindi visibile quando i dati sono pochi, cioè
quando si è più tentati di mantenerle.

L’**embargo**, che il libro di López de Prado affianca alla purga, qui invece
non serve, e chi li adotta entrambi scarta dati per difendersi da un rischio
che non esiste. L'embargo introduce una zona di esclusione anche *dopo* il
blocco di test, e serve quando un blocco di addestramento segue nel tempo un
blocco di prova, come nelle validazioni incrociate combinatorie, in cui i fold
si alternano lungo la serie. Nella validazione a origine mobile, invece, il
training è sempre un prefisso della serie, o con la finestra scorrevole un
tratto che finisce dove comincia il test, e il test è sempre il blocco
immediatamente successivo: nessun dato di addestramento segue mai un dato di
prova, e una zona di esclusione a destra non avrebbe niente da proteggere.

`````

La {numref}`fig-purga-al-confine` mostra la regola applicata agli indici: ciò
che conta è dove cade il bersaglio di ogni riga, non quanto indietro la riga
guarda.

```{figure} ../figures/purga-al-confine.svg
:name: fig-purga-al-confine
:alt: "Le ultime dieci righe di training e la prima di test, una per riga. Ogni riga ha a sinistra la finestra di 7 giorni che legge, fino al proprio giorno compreso, e a destra il bersaglio, 7 giorni dopo. Una linea verticale segna il confine, subito dopo l'ultimo giorno che la riga di test conosce. Le 6 righe più vicine al confine hanno il bersaglio oltre il confine e sono barrate: sono quelle da togliere, una in meno dei giorni d'anticipo. La riga di test legge 4 giorni che sono bersagli di righe tenute, e non è una fuga."
:width: 100%

Le ultime dieci righe di training e la prima di test, con un orizzonte di una
settimana. Si eliminano le sei righe il cui bersaglio cade oltre il confine,
una in meno dei giorni d'anticipo. La riga di test legge fra le sue feature
giorni che sono bersagli di righe mantenute, e non c'è fuga di informazione,
perché al momento della previsione quei giorni sono già passati.
```

## Prevedere più passi avanti

Spesso un solo passo non basta: servono le vendite dei prossimi 30 giorni, e
non soltanto quelle di domani. Le strategie possibili sono tre, e ciascuna
comporta un compromesso diverso.

`````{tab} Elementare

Hai già incontrato le prime due strade nell’{doc}`apertura del capitolo
</SerieTemporali/overview>`, con la temperatura di domenica, e adesso hanno un
nome. La strategia **ricorsiva** è quella in cui il lunedì previsto viene
trattato come misurato per arrivare a martedì: un solo modello a un passo,
applicato a catena, economico ma con l'errore che si trascina da un giorno
all'altro. La strategia **diretta** è quella del metodo costruito apposta per
domenica: un modello *diverso* per ogni orizzonte, che non eredita gli errori
degli altri. Servono però tanti modelli, e c'è anche un altro difetto: nessun
modello sa che cosa hanno risposto gli altri, e le previsioni, messe una
accanto all'altra, possono descrivere andamenti che non stanno insieme.

La strategia **multi-output** usa un unico modello che produce in una volta
sola tutti i trenta giorni futuri, invece che uno alla volta. Poiché le
previsioni escono insieme da un modello solo, i giorni vicini ricevono di
solito valori che vanno d'accordo: è la soluzione naturale per le reti neurali,
che possono avere molte uscite.

`````

`````{tab} Superiore

Supponiamo di voler prevedere $h$ passi, $\hat{y}_{t+1}, \dots, \hat{y}_{t+h}$,
a partire dalla riga $t$, che legge fino a $y_t$ compreso. Le strategie sono
le seguenti:

- Ricorsiva (o *iterata*): si stima un solo modello a un passo,
  $\hat{y}_{t+1}=f(y_t, y_{t-1}, \dots)$, e lo si applica in cascata,
  reinserendo come input le sue previsioni,
  $\hat{y}_{t+2}=f(\hat{y}_{t+1}, y_t, \dots)$. Se il modello a un passo è
  approssimato, il suo errore si riapplica a ogni passo; se è lineare e ben
  specificato, la ricorsione fornisce la previsione ottima.
- Diretta: si addestra un modello distinto $f_j$ per ciascun passo
  $j=1,\dots,h$, con $\hat{y}_{t+j}=f_j(y_t, y_{t-1}, \dots)$. Nessun errore di
  specificazione viene ereditato, ma i modelli da stimare sono $h$, la varianza
  è maggiore e non c'è alcuna coerenza imposta fra i passi.
- Multi-output (MIMO): si stima un'unica funzione a valori vettoriali,
  $(\hat{y}_{t+1}, \dots, \hat{y}_{t+h}) = f(y_t, y_{t-1}, \dots)$, che prevede
  tutti gli orizzonti insieme e condivide fra loro i parametri (è la forma
  tipica delle reti neurali, con $h$ neuroni in uscita). Se la loss somma
  soltanto gli errori dei singoli orizzonti, però, le dipendenze fra l'uno e
  l'altro non vengono modellate.

La crescita dell'incertezza con l'orizzonte riguarda tutte e tre le strategie:
fra $t$ e $t+h$ cadono $h$ innovazioni ancora da osservare.

`````

Nessuna strategia è sempre la migliore, e la regola della validazione temporale
continua a valere: [qualunque strategia si scelga, la si valuta con il
walk-forward, senza mai mescolare l'ordine del tempo]{.pt-matita}.

## In pratica: walk-forward e MASE con NumPy

Lo split walk-forward e la MASE si scrivono in poche righe di {doc}`NumPy
</Python/numpy>`, la libreria di calcolo numerico, senza nient'altro. La serie
è sintetica, con una leggera tendenza a salire e un ciclo di sette giorni. Su
di essa confrontiamo due linee di base: il naive stagionale, che ripete
l'ultima settimana, e il naive semplice, che ripete l'ultimo valore.

```python
import numpy as np

def walk_forward_split(n, min_train, horizon):
    """Split cronologico a finestra espansa (walk-forward / backtesting):
    restituisce coppie (indici_train, indici_test) col test sempre nel futuro."""
    for t in range(min_train, n - horizon + 1, horizon):
        yield np.arange(t), np.arange(t, t + horizon)

def mase(y_vero, y_pred, scalatore):
    """MASE: MAE del modello sul test, diviso per lo scalatore, che è il MAE
    del naive a passo m calcolato in-sample sul training."""
    return np.mean(np.abs(y_vero - y_pred)) / scalatore

# --- serie sintetica: trend leggero + stagionalità settimanale + rumore ---
rng = np.random.default_rng(0)
n, m = 140, 7
t = np.arange(n)
serie = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / m) + rng.normal(0, 0.4, n)

# Lo scalatore è il naive a passo m (la serie ha un ciclo di 7 giorni: il
# metro giusto è chi copia la settimana scorsa, non chi copia ieri) ed è
# fissato UNA volta sul training iniziale, così i MASE delle varie
# iterazioni sono tutti espressi nella stessa unità e si possono mediare.
scalatore = np.mean(np.abs(serie[m:28] - serie[:28 - m]))
scalatore_1 = np.mean(np.abs(serie[1:28] - serie[:27]))   # il metro a un passo

mase_stagionale, mase_semplice = [], []
mase_stag_1, mase_sempl_1 = [], []          # gli stessi due, con l'altro metro
for idx_train, idx_test in walk_forward_split(n, min_train=28, horizon=m):
    storia, futuro = serie[idx_train], serie[idx_test]
    # naive stagionale: ricicla l'ultimo ciclo osservato. np.resize lo ripete
    # quanto serve se l'orizzonte supera m: e' la formula con k, in NumPy
    pred_stagionale = np.resize(storia[-m:], len(futuro))
    pred_semplice = np.full(len(futuro), storia[-1])   # ripeti l'ultimo valore
    mase_stagionale.append(mase(futuro, pred_stagionale, scalatore))
    mase_semplice.append(mase(futuro, pred_semplice, scalatore))
    mase_stag_1.append(mase(futuro, pred_stagionale, scalatore_1))
    mase_sempl_1.append(mase(futuro, pred_semplice, scalatore_1))

print(f"iterazioni di walk-forward: {len(mase_stagionale)}")
print(f"MASE medio - naive stagionale: {np.mean(mase_stagionale):.3f}")
print(f"MASE medio - naive semplice:   {np.mean(mase_semplice):.3f}")
print("con il metro a un passo invece che a sette:")
print(f"MASE medio - naive stagionale: {np.mean(mase_stag_1):.3f}")
print(f"MASE medio - naive semplice:   {np.mean(mase_sempl_1):.3f}")

# lo stesso conto su dieci semi: lo scalatore e' stimato su ventun differenze
# sole, quindi il metro balla, ed e' bene sapere di quanto
def mase_stagionale_con(seme):
    rng = np.random.default_rng(seme)
    s = 10 + 0.05 * t + 3 * np.sin(2 * np.pi * t / m) + rng.normal(0, 0.4, n)
    sc = np.mean(np.abs(s[m:28] - s[:28 - m]))
    return np.mean([mase(s[te], np.resize(s[tr][-m:], len(te)), sc)
                    for tr, te in walk_forward_split(n, 28, m)])

su_dieci = [mase_stagionale_con(seme) for seme in range(10)]
print(f"su dieci semi diversi: da {min(su_dieci):.2f} a {max(su_dieci):.2f}")
```

```text
iterazioni di walk-forward: 16
MASE medio - naive stagionale: 1.056
MASE medio - naive semplice:   5.058
con il metro a un passo invece che a sette:
MASE medio - naive stagionale: 0.343
MASE medio - naive semplice:   1.643
su dieci semi diversi: da 0.81 a 1.36
```

Il naive stagionale ottiene $1{,}06$, un valore vicino a uno, ed era
prevedibile: su una serie con un ciclo settimanale è lui a fare da scala al
denominatore, quindi viene confrontato con sé stesso. Il valore non è uguale a
uno perché il denominatore è stimato su ventun differenze soltanto, e su dieci
semi diversi il valore oscilla fra $0{,}81$ e $1{,}36$. Il naive semplice, che
ignora il ciclo settimanale, ottiene $5{,}06$: sbaglia cinque volte tanto. Su
una serie stagionale il termine di paragone giusto è dunque il naive
stagionale, e un modello che non lo supera non serve.

La scelta della scala cambia il verdetto. Si incontra spesso la scorciatoia di
mettere al denominatore il naive a un passo invece che a sette: con questa
scala gli stessi due predittori ottengono $0{,}343$ e $1{,}643$, e il primo
sembrerebbe molto bravo. Eppure non ha previsto meglio di prima, e il rapporto
fra i due è rimasto lo stesso: è cambiata soltanto la scala di riferimento, e
con essa la posizione rispetto a uno. In questo stanno il pregio della MASE e
insieme la sua insidia maggiore: [un numero senza unità di misura dice subito
se un modello fa meglio di una previsione ingenua, purché si dichiari quale
previsione ingenua si è usata]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Con i dati tabellari gli esempi si mescolano sempre, ma mescolare i dati di
  una serie falsa quasi sempre la misura. Mettere futuro e passato nello stesso
  mucchio è come far esercitare lo studente sul 4 e sul 5 marzo e poi
  interrogarlo sul 3: la sua previsione sembrerà straordinaria, ma non lo è.
  Ogni dato su cui ci si allena deve venire prima, nel tempo, di ogni dato su
  cui si verifica.
- Si valuta provando all'indietro (*backtesting*): ci si colloca in un giorno
  del passato, si prevede il seguito, si confronta la previsione con ciò che è
  accaduto, e poi si sposta quel giorno in avanti e si ripete. Il tratto su cui
  ci si allena può allungarsi ogni volta (finestra espansa) o mantenere la
  stessa lunghezza e spostarsi in avanti (finestra scorrevole), come nella
  {numref}`fig-walk-forward-validazione`. Anche le manopole del modello si
  regolano a ogni prova, guardando solo il prima.
- Le misure d'errore che dipendono dall'unità della serie (500 è ottimo per un
  PIL in milioni di euro e disastroso per la temperatura) non si possono
  confrontare fra serie diverse. La percentuale elimina l'unità di misura, ma
  ha difetti propri, a cominciare dalle scale in cui lo zero non è uno zero
  vero. La misura che funziona è la MASE: dice quanto sbagli rispetto a chi si
  limita a copiare, e se viene 1 sbagli quanto lui, se viene $0{,}5$ la metà.
  Non è però una gara alla pari, perché chi copia corre a un passo solo (di un
  giorno o di un ciclo) e sulla strada già percorsa: sbagliare quanto lui a
  dodici giorni di distanza è un risultato molto migliore che sbagliare quanto
  lui sul giorno dopo. Va dichiarato quale modo di copiare si è messo al
  denominatore, perché su una serie con un ciclo settimanale il paragone giusto
  è con chi copia la settimana precedente, e cambiando paragone cambia il
  verdetto.
- Il modello deve sempre battere le linee di base: chi risponde sempre con la
  media, chi copia l'ultimo valore, chi copia il ciclo precedente, chi prolunga
  la retta fra il primo e l'ultimo punto. Se non le supera, non serve.
- Una serie si trasforma in una tabella dando al modello, per ogni giorno, un
  riassunto del suo passato recente: i valori dei giorni precedenti, le medie
  degli ultimi giorni, il calendario e poche onde regolari che indicano il
  punto del ciclo in cui ci si trova. Nella riga non deve entrare niente che
  venga dal futuro, nemmeno indirettamente. Al confine fra i giorni di
  allenamento e quelli di prova, però, la regola si viola da sola, perché le
  ultime righe di allenamento chiedono il valore di giorni che cadono già oltre
  il confine. Queste righe si eliminano, e sono una in meno dei giorni
  d'anticipo: è la purga.
- Per prevedere molti giorni ci sono tre modi: un giorno alla volta, usando
  come dato la propria previsione (ricorsivo: economico, ma l'errore si
  trascina); un modello per ciascun giorno futuro (diretto: robusto, ma i
  modelli da stimare si moltiplicano); un solo modello che li produce tutti
  insieme (multi-output).
- Una previsione che dichiara una forbice («fra 22 e 26 gradi») di solito la
  dichiara più stretta di quanto sarebbe corretto, perché i suoi calcoli
  trattano come certi i numeri del modello e il modello stesso. L'errore però
  non va sempre in quel verso: con salti rari e grandi, una forbice stretta può
  coprire più di quanto promette, e una larghissima copre sempre meno. Lo si
  controlla contando quante volte il valore vero cade dentro la forbice, e qui,
  a differenza di quanto accade con le altre misure, non si cerca né il valore
  più alto né il più basso: deve venire quello promesso, perché una forbice
  larga il doppio copre quasi sempre e non dice più niente.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Con le serie temporali la cross-validation con shuffle produce *leakage* e
  stime dell'errore troppo ottimiste, salvo in un caso ristretto: un modello
  puramente autoregressivo con errori incorrelati {cite}`bergmeir2018note`.
  Ogni dato di training deve precedere nel tempo ogni dato di validazione. Al
  confine la regola va difesa con la purga, non con l'embargo, che qui non ha
  nulla da proteggere: se la riga $t$ legge fino a $y_t$ e ha bersaglio
  $y_{t+h}$, si eliminano le $h-1$ righe il cui bersaglio cade oltre l'ultimo
  istante noto alla prima riga di test, cioè `gap` $= h-1$.
- Si valida con il walk-forward (backtesting): split cronologici ripetuti,
  con il test sempre nel futuro, a finestra espansa (tutto il
  passato) o scorrevole (ampiezza fissa) {cite}`hyndman2021forecasting`. Gli
  iperparametri si scelgono all'interno dello schema, su ogni training, con un
  walk-forward annidato.
- MAE e RMSE dipendono dalla scala della serie. La MAPE ha problemi con gli
  zeri ed è asimmetrica, e la sMAPE non attenua quell'asimmetria, ma la
  rovescia. La MASE {cite}`hyndman2006another` scala l'errore dividendolo per
  quello del naive in-sample a passo $m$, ed è adimensionale; il denominatore,
  però, è una scala e non un avversario, e il valore di $m$ usato fa parte del
  risultato. Per le previsioni probabilistiche si usa la pinball loss, un
  punteggio proprio che premia insieme calibrazione e finezza. La calibrazione
  si controlla a parte, con la copertura empirica, che a differenza di tutte le
  altre misure non va né minimizzata né massimizzata, ma deve coincidere con il
  livello dichiarato.
- Il modello deve sempre battere le linee di base: media, naive, naive
  stagionale e drift; per il naive stagionale
  $\hat y_{T+h} = y_{T+h-m(k+1)}$, con $k = \lfloor (h-1)/m \rfloor$. Se non le
  supera, non serve.
- Il feature engineering temporale (lag, finestre mobili, calendario, termini
  di Fourier) riduce il forecasting a un problema supervisionato tabellare. Non
  deve mai usare informazione proveniente dal futuro, nemmeno nelle statistiche
  con cui si scalano le colonne.
- Per la previsione a più passi si sceglie fra la strategia ricorsiva
  (economica, e ottima se il modello a un passo è lineare e ben specificato, ma
  se non è ben specificato il suo errore si riapplica a ogni passo), quella
  diretta (un modello per orizzonte, più varianza) e quella multi-output (un
  solo modello per tutti i passi).
- Le bande di previsione sono di solito troppo strette, perché il loro calcolo
  tratta come certi i parametri stimati, il modello scelto e la persistenza
  delle regolarità {cite}`hyndman2021forecasting`. La normalità degli scarti è
  un'ipotesi distinta, il cui effetto ha un verso che dipende dal livello: con
  code pesanti una banda nominale all’80% copre di più, una al 99% di meno. Se
  si considera anche la stima dei parametri, sulle bande strette il segno
  dell'errore dipende da storia, orizzonte e code, mentre sulle bande larghe le
  due sottostime si sommano. Su un AR(1) gaussiano con coefficiente $0{,}6$,
  trenta osservazioni e parametri stimati ai minimi quadrati, un intervallo
  nominale all’80% copre il 77,7% a un passo e il 73,8% a cinque.
```

`````
