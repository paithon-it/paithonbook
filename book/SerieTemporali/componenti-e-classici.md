---
titolo_ricerca: "ARIMA e Holt-Winters: i modelli classici delle serie"
descrizione: "Come si scompone una serie temporale in trend e stagionalità e
  come funzionano AR, ARIMA, SARIMAX, il lisciamento esponenziale e il filtro di
  Kalman."
---
# Componenti e modelli classici: da ARIMA a Holt-Winters

Nel 1970 George Box e Gwilym Jenkins pubblicarono, in appendice al loro libro,
una tabella destinata a diventare il banco di prova di generazioni di
statistici: il numero mensile di passeggeri delle linee aeree internazionali
dal 1949 al 1960 {cite}`box2015time`. In quella serie si riconoscono tre
andamenti sovrapposti. Il primo è una crescita costante, dovuta all'espansione
del trasporto aereo in quei dodici anni: ogni anno si volava più dell'anno
precedente. Il secondo è un'oscillazione stagionale, con un picco ogni estate e
un calo ogni inverno, regolare come le stagioni che la producono. Il terzo è
una variazione irregolare, che nessuna regola spiega. Box e Jenkins notarono
anche un dettaglio decisivo: l'ampiezza delle oscillazioni estive *cresceva*
insieme al numero dei passeggeri. I modelli classici di serie temporale partono
da qui, cioè dal separare questi tre andamenti, o dal togliere i primi due,
prima di provare a prevedere.

## Scomporre una serie: trend, stagionalità, residuo

Il primo strumento, più antico dei computer, è la **decomposizione**, che separa
una serie nelle sue componenti. Le componenti sono tre, e la
{numref}`fig-serie-decomposizione` le mostra una sotto l'altra, sotto la serie
di partenza e sullo stesso asse dei tempi.

```{figure} ../figures/serie-decomposizione.svg
:name: fig-serie-decomposizione
:alt: Quattro pannelli impilati che condividono l'asse del tempo. Dall'alto: la serie osservata con tendenza e oscillazione; il trend, una linea liscia crescente; la stagionalità, un'onda periodica regolare; il residuo, piccole barrette attorno allo zero. Ogni pannello è disegnato alla propria scala verticale.
:width: 100%

La serie osservata (in alto) è la somma di tre componenti: una **tendenza** di
fondo (in inglese *trend*, termine usato anche in italiano), una
**stagionalità** che si ripete a intervalli regolari e un **residuo**
irregolare, che oscilla attorno allo zero. Ciascuno dei tre pannelli in basso ha
la propria scala verticale, perché si veda la forma di ogni componente; nella
serie in alto, l'onda stagionale è alta circa tre volte e mezzo le barrette del
residuo.
```

`````{tab} Elementare

Nella bolletta della luce si sommano tre parti diverse. La prima è una spesa di
base, il canone, che cambia poco e semmai cresce lentamente di anno in anno: è
il *trend*, la direzione di fondo. La seconda è una parte stagionale, che sale
d'estate per il condizionatore e d'inverno per le luci accese più a lungo, e che
si ripete uguale ogni anno. La terza è l'imprevisto: il mese in cui sei stato in
ferie e hai consumato meno, o quello in cui un ospite ha lasciato tutto acceso.
Sono piccoli scarti che non seguono nessuna regola, e formano il *residuo*.

Scomporre una serie vuol dire guardare la bolletta e poter dire: «di questi 90
euro, 60 sono il canone di base, 25 dipendono dalla stagione calda e 5 sono
capitati per caso». Separate le tre parti, ciascuna si capisce e si prevede più
facilmente: prolunghi il canone nel futuro, ripeti la stagione, e
dell'imprevisto puoi dire soltanto quanto è grande di solito.

Le tre parti si separano con delle medie. Il canone di un mese si ottiene come
media di un anno intero centrato su quel mese, cioè del mese stesso, dei sei
mesi precedenti e dei sei successivi. In tutto sono tredici mesi, uno in più di
un anno, e il primo e l'ultimo cadono nello stesso mese dell'anno, a dodici
mesi di distanza: per la bolletta di gennaio sono il luglio scorso e il luglio
prossimo. Per questo ciascuno dei due conta per metà, e così ogni mese dell'anno
entra nella media una volta sola.

In una media fatta così la stagione scompare. La stagione misura quanto ciascun
mese sta sopra o sotto la media del suo anno, e sull'anno intero la spesa per il
condizionatore d'estate e per le luci d'inverno si compensa con i mesi in cui si
spende meno. Anche l'imprevisto, che non segue regole, su tredici mesi si
compensa in buona parte. Tolto il canone restano la stagione e l'imprevisto. La
stagione si riconosce perché si ripete uguale ogni anno, e la si stima con la
media di tutti i gennai, poi di tutti i febbrai, e così via. Ciò che resta dopo
aver tolto anche la stagione è l'imprevisto.

`````

`````{tab} Superiore

Si assume che la serie osservata $x_t$ sia composta da tre componenti latenti:
un trend-ciclo $T_t$, una stagionalità $S_t$ di periodo $m$ (12 per dati
mensili, 4 per dati trimestrali) e un residuo $R_t$. Si osservi la notazione: la
$T$ con il pedice indica il trend, mentre la $T$ senza pedice, che ricorre in
tutto il capitolo, indica l'ultimo istante osservato. Le due forme canoniche
della decomposizione sono il modello additivo e quello moltiplicativo:

$$
x_t = T_t + S_t + R_t
\qquad\text{oppure}\qquad
x_t = T_t \times S_t \times R_t .
$$

Nel modello additivo l'ampiezza della stagionalità è *costante* in valore
assoluto: l'estate aggiunge sempre lo stesso numero di unità, qualunque sia il
livello della serie. Nel modello moltiplicativo l'ampiezza è invece
*proporzionale* al livello: l'estate aggiunge una percentuale, e quindi la sua
oscillazione cresce insieme alla serie, come nel caso dei passeggeri delle
linee aeree. Se i valori sono tutti positivi, un modello moltiplicativo si
linearizza passando al logaritmo, che lo riporta al caso additivo: $\log x_t =
\log T_t + \log S_t + \log R_t$.

Il ritorno alla scala originale richiede attenzione, perché è il passo che si
dimentica più spesso. Se si modella $\log x_t$ e poi si esponenzia la
previsione, si ottiene la mediana di $x_{T+h}$ e non la media. Con errori
simmetrici, infatti, la previsione sui logaritmi è insieme media e mediana;
l'esponenziale, che è crescente, porta la mediana nella mediana, ma non commuta
con il valore atteso: per una gaussiana di media $\mu$ e deviazione standard
$\sigma$ $\mathbb{E}[e^X] = e^{\mu+\sigma^2/2}$. Con $\sigma = 0{,}3$ la
previsione esponenziata sottostima la media del $4{,}4\%$, e il fattore di
correzione vale $e^{\sigma^2/2}$. Esponenziare, però, non è sempre un errore:
se l'obiettivo è la mediana, come accade quando si valuta con il MAE o con la
*pinball loss* al quantile $0{,}5$ della {doc}`sezione su validazione e
feature </SerieTemporali/validazione-e-feature>`, esponenziare è corretto. Se
invece serve la media, perché si sommano le previsioni di più prodotti o perché
si valuta con l'RMSE, la correzione va applicata
{cite}`hyndman2021forecasting`.

Nella decomposizione classica (*classical decomposition*) $T_t$ si stima con una
**media mobile centrata**; quando $m$ è pari serve la media $2\times m$, che per
$m=12$ è

$$
\hat{T}_t = \tfrac{1}{24}\,x_{t-6} + \tfrac{1}{12}\sum_{j=-5}^{5} x_{t+j}
+ \tfrac{1}{24}\,x_{t+6},
$$

cioè una media di tredici termini con gli estremi a metà peso, in modo che ogni
mese dell'anno abbia lo stesso peso e la stagionalità si annulli. La componente
$S_t$ è poi la media, mese per mese, di $x_t - \hat{T}_t$, ricentrata a somma
zero, e $R_t$ è il resto. Il metodo ha due limiti: il trend manca per $m/2$
punti a ciascun estremo della serie, cioè nel tratto che servirebbe per
prevedere, e la stagionalità è imposta identica ogni anno. STL (*Seasonal-Trend
decomposition using Loess*) {cite}`cleveland1990stl` li supera entrambi. Il
metodo alterna due regressioni locali: una sulle sottoserie formate dallo
stesso mese dei diversi anni, che dà una stagionalità libera di evolvere
lentamente, e una sulla serie destagionalizzata, che dà il trend. Nella
versione robusta, che nelle librerie va di solito richiesta, un ciclo esterno
assegna pesi bassi ai punti anomali, in modo che un picco isolato non deformi
le componenti {cite}`hyndman2021forecasting`. La decomposizione STL è additiva,
quindi una stagionalità moltiplicativa si decompone sul logaritmo.

`````

Le tre componenti si possono ricomporre in due modi, e la scelta fra i due ha
conseguenze. Nella forma **additiva** la stagione aggiunge sempre la stessa
quantità, per esempio gli stessi euro in più ogni estate, qualunque sia il giro
d'affari. Nella forma **moltiplicativa** la stagione moltiplica, cioè aggiunge
una percentuale, e quindi cresce insieme al resto della serie. È il caso dei
passeggeri delle linee aeree di Box e Jenkins, nei quali i picchi estivi si
alzavano man mano che il traffico cresceva. La {numref}`fig-stagione-due-forme`
mette a confronto le due forme, e aggiunge un terzo grafico che le riconduce
l'una all'altra.

```{figure} ../figures/stagione-additiva-e-moltiplicativa.svg
:name: fig-stagione-due-forme
:alt: Tre grafici affiancati, ciascuno con quattro anni di dati mensili, la linea di tendenza tratteggiata e una freccia verticale che misura l'altezza del picco estivo sopra la tendenza, nel primo anno e nell'ultimo. Nel primo grafico la stagione è additiva e le due frecce misurano tutte e due ventidue: la stessa cifra ogni anno. Nel secondo la stagione è moltiplicativa e le due frecce misurano venticinque virgola sei e quarantaquattro virgola tre: l'oscillazione cresce insieme al livello. Nel terzo si disegna il logaritmo della seconda serie, e le due frecce tornano lunghe uguali. In fondo: portare la serie sui logaritmi riporta una stagione moltiplicativa al caso additivo.
:width: 100%

La freccia misura di quanto il picco estivo supera la tendenza, nel primo anno e
nell'ultimo. Con la stagione additiva le due misure coincidono; con quella
moltiplicativa la seconda vale $1{,}7$ volte la prima; sul logaritmo della
stessa serie le due misure tornano uguali.
```

Un esempio molto piccolo rende concreta la differenza. Consideriamo le vendite
di una gelateria nei quattro trimestri di un anno, in migliaia di euro:

$$
x = (\underbrace{20}_{\text{inverno}},\ \underbrace{45}_{\text{primav.}},\ \underbrace{80}_{\text{estate}},\ \underbrace{35}_{\text{autunno}}).
$$

Con un solo anno di dati la tendenza non si può ancora stimare, perché per dire
se le vendite salgono o scendono servirebbero più anni. Si può stimare invece il
**livello** attorno a cui l'anno oscilla, cioè la media dei quattro trimestri,
che indichiamo con $\bar{x}$ (la barra sopra una lettera indica una media):

$$
\bar{x} = (20+45+80+35)/4 = 45.
$$

La stagionalità additiva, che indichiamo con $S^{\text{add}}$, è la quantità che
ogni trimestre aggiunge o toglie rispetto a quel livello; le tre lettere in alto
sono soltanto un'etichetta che la distingue dalla stagionalità moltiplicativa,
definita subito dopo, e non un esponente. I
quattro valori stanno fra parentesi tutti insieme perché formano una lista
ordinata, con un valore per trimestre:

$$
S^{\text{add}} = (20-45,\ 45-45,\ 80-45,\ 35-45) = (-25,\ 0,\ +35,\ -10).
$$

Si noti che questi scarti hanno somma zero: sono scarti *dalla media*, e per
definizione di media quelli positivi compensano esattamente quelli negativi. La
stagionalità moltiplicativa è invece il rapporto fra ogni trimestre e il
livello:

$$
S^{\text{mol}} = \left(\tfrac{20}{45},\ \tfrac{45}{45},\ \tfrac{80}{45},\ \tfrac{35}{45}\right)
\approx (0{,}44,\ 1{,}00,\ 1{,}78,\ 0{,}78),
$$

fattori che hanno media $1$ invece di somma zero, come si verifica subito:
$0{,}44+1{,}00+1{,}78+0{,}78 = 4$, che diviso per quattro dà $1$. Le due forme
dicono la stessa cosa in modo diverso. Il modello additivo dice «d'estate si
vendono 35 mila euro *in più* del solito»; quello moltiplicativo dice «d'estate
si vende il 78% *in più*». Moltiplicare per $1{,}78$ e aggiungere il $78\%$ sono
la stessa operazione: $1$ è il valore di partenza e $0{,}78$ l'aggiunta.

La differenza fra le due forme si vede quando il livello cambia. Se l'anno
prossimo la gelateria raddoppia il giro d'affari, e il livello passa da 45 a 90,
il modello additivo continua a prevedere +35 mila euro d'estate, e quindi
sottostima la stagione. Il modello moltiplicativo continua invece a prevedere
+78%, che su un livello di 90 dà +70 mila, cioè uno scarto raddoppiato. Il
residuo, infine, è ciò che resta dopo aver tolto il livello e la stagione. Se
questa estate le vendite fossero state $82$, con il livello ($45$) e lo scarto
estivo ($+35$) stimati sugli anni precedenti, il residuo di quel trimestre
sarebbe $82 - (45 + 35) = 2$.

[Le due forme sono in realtà la stessa scomposizione, misurata su due scale
diverse]{.pt-matita}, e per passare dall'una all'altra basta cambiare scala: al
posto delle vendite si prendono i loro logaritmi, che trasformano una
moltiplicazione in una somma. In base dieci il logaritmo di 10 è 1, quello di
100 è 2, quello di 1000 è 3: ogni volta che il numero si moltiplica per dieci,
il logaritmo aumenta di uno. Sulla scala dei logaritmi, quindi, la stagione
della gelateria non moltiplica più per $1{,}78$, ma aggiunge sempre la stessa
quantità. Box e Jenkins seguirono questa strada per la serie dei passeggeri
aerei, e per la stessa ragione i modelli additivi trattano bene anche una
stagione moltiplicativa, purché la serie venga prima portata sulla scala in cui
quella stagione si somma.

## Stazionarietà e differenziazione

L’{doc}`apertura del capitolo </SerieTemporali/overview>` ha presentato la
**stazionarietà** con l'immagine del fiume stabile. In termini precisi, una
serie è stazionaria quando lungo tutta la serie restano invariati tre aspetti:
il valore attorno a cui oscilla, l'ampiezza delle oscillazioni e il modo in cui
due istanti si somigliano. Il terzo aspetto è il più importante: la somiglianza
fra due istanti dipende soltanto dalla distanza fra loro, e non dalla posizione
in cui cadono nel calendario.[^senso-debole]

Il terzo aspetto conta più degli altri due perché i primi due riguardano *dove*
si trova la serie e *quanto* oscilla, cioè proprietà che si vedono a occhio e si
correggono facilmente, mentre il terzo riguarda la memoria della serie, da cui
si ricava una previsione. Se il legame fra un giorno e il successivo è di un
tipo a gennaio e di un altro a luglio, la serie non segue una regola sola ma
due. Un modello che ne stima una sola troverà allora una regola intermedia, che
non vale né a gennaio né a luglio.

Quasi tutti i modelli classici richiedono la stazionarietà, e la ragione sta
nel modo in cui sono costruiti. Questi modelli stimano pochi parametri su tutta
la serie (come la frazione con cui il valore di ieri pesa su quello di oggi, o
l'ampiezza tipica delle scosse casuali) e poi li usano, invariati, per
prevedere. Se la media, l'ampiezza delle oscillazioni o il legame fra un giorno
e il successivo cambiano nel tempo, un solo insieme di parametri descrive bene
un tratto della serie e male un altro. La stazionarietà è quindi la condizione
che rende sensato stimare i parametri una volta sola. Per questo si toglie alla
serie ciò che la rende non stazionaria, di solito la tendenza e la
stagionalità, e si modella la parte che resta, che *oscilla sempre allo stesso
modo*.

Lo strumento più noto è la **differenziazione**, che sostituisce ogni valore con
la sua variazione rispetto al valore precedente:

$$
\nabla x_t = x_t - x_{t-1}.
$$

Il simbolo $\nabla$ si legge «nabla». In altri contesti lo stesso simbolo indica
il gradiente, che qui non ha alcun
ruolo, nemmeno quando il simbolo porta un pedice, come nella differenza
stagionale.

Se la serie è $100, 110, 120, 130$, che cresce di $10$ a ogni passo, la serie
differenziata è $10, 10, 10$: la crescita è scomparsa, e al suo posto resta una
costante. Una serie così regolare mostra bene il meccanismo, ma soltanto
quello. Le serie reali contengono anche delle scosse casuali, ed è il
comportamento di queste scosse a decidere se differenziare sia la scelta giusta
oppure no.

Una tendenza può essere di due tipi, e ciascuno richiede un trattamento diverso.
Una tendenza è **deterministica** quando l'effetto di una scossa si riassorbe:
la serie si allontana per un istante dalla sua traiettoria e al passo successivo
è di nuovo dove la regola la vuole, come se nulla fosse accaduto. Il nome dice
appunto che la regola è fissata una volta per tutte, e il caso non la modifica.
Una tendenza è invece **stocastica**, cioè governata dal caso, quando la scossa
entra nel livello della serie e vi rimane. Da quel momento la serie procede per
sempre più in alto o più in basso di dove sarebbe andata, come il prezzo di
un'azione che dopo un crollo riparte dal valore raggiunto e non da quello che
avrebbe avuto senza il crollo.

I due tipi non si distinguono dalla pendenza, e classificarli in base a essa è
l'errore da evitare: anche una serie che si muove a caso può avere una spinta di
fondo verso l'alto, e seguire in media una retta. Li distingue invece l'effetto
di una scossa. La {numref}`fig-scossa-che-resta` lo mostra applicando la stessa
scossa alle due serie nello stesso istante.

```{figure} ../figures/scossa-che-resta.svg
:name: fig-scossa-che-resta
:alt: "Due grafici affiancati, stesso asse verticale, con il tempo in orizzontale. Le due serie partono dallo stesso valore, salgono con la stessa spinta e ricevono le stesse scosse, fra cui una grossa, di più 18, al settimo istante, segnata in tutti e due i grafici da una freccia verticale. A sinistra, «tendenza deterministica», la serie oscilla attorno a una retta tratteggiata: nell'istante della scossa schizza sopra la retta, e già il punto dopo, cerchiato, è tornato ad appoggiarsi alla retta come tutti gli altri. A destra, «tendenza stocastica», il tratteggio è il cammino che la serie avrebbe fatto senza quella scossa: dall'istante della scossa in poi le due linee corrono parallele, e la distanza fra loro all'ultimo istante è segnata «ancora più 18», la stessa di quando la scossa è arrivata."
:width: 100%

Le due serie partono dallo stesso valore, salgono con la stessa spinta e
ricevono le stesse scosse. A sinistra la scossa si somma alla retta, e al passo
successivo è già scomparsa; a destra si somma al valore precedente, cioè al
livello, e da quel momento la serie resta diciotto unità sopra il percorso che
avrebbe seguito senza la scossa. Entrambe le serie salgono, e a distinguerle è
ciò che resta della scossa, non la pendenza.
```

La serie che si muove a caso, con una scossa che entra nel livello e vi rimane,
ha un nome che ricorre nei manuali e nel codice: **passeggiata aleatoria**
(*random walk*). È il processo $x_t = x_{t-1} + \varepsilon_t$, in cui ogni
valore è uguale al precedente più una scossa, e nient'altro. Per riconoscerla si
differenzia la serie e si esamina ciò che resta. Le differenze fra ogni valore e
il precedente si chiamano *differenze prime*, perché l'operazione si può
ripetere. Alla serie differenziata si chiedono due cose: che sia stazionaria, e
che sia rimasta puro rumore, cioè che nessun giorno somigli al precedente più di
quanto somigli a un giorno qualunque. Alla prima domanda rispondono i test ADF e
KPSS, alla seconda il test di Ljung-Box, e la procedura di Box e Jenkins li
applica in sequenza. Se la serie differenziata supera entrambe le prove, non
mostra più alcuna struttura, e la serie di partenza è compatibile con una
passeggiata aleatoria.

Sapere di avere davanti una passeggiata aleatoria serve soprattutto a non farsi
ingannare da un grafico. La previsione a un passo di una passeggiata aleatoria
è, per costruzione, l'ultimo valore osservato. Disegnata sopra la serie reale,
la curva prevista la ricalca con un giorno di ritardo, e sembra molto accurata.
In realtà il modello non ha imparato nulla, come mostra il fatto che quella
previsione coincide con la più semplice delle linee di base, «ripeti l'ultimo
valore», che la
{doc}`sezione sulla validazione </SerieTemporali/validazione-e-feature>`
chiamerà *naive*.

Su una serie di questo tipo l'unica previsione giustificata a orizzonte lungo è
una retta che parte dall'ultimo valore osservato: orizzontale se la serie non ha
una spinta di fondo, inclinata quanto la spinta se la serie ce l'ha. Intorno
alla retta sta una banda d'incertezza, che si allarga come la radice quadrata
del numero di passi in avanti. La ragione è che le scosse future sono
indipendenti, e quando si sommano scosse indipendenti si sommano le loro
varianze. Dopo $h$ passi la varianza è quindi $h$ volte quella di un passo, e la
larghezza della banda, proporzionale alla deviazione standard, cresce come
$\sqrt{h}$.

La differenziazione è il trattamento adatto alla tendenza stocastica, e nei
modelli ARIMA non ha alternative. Su una tendenza deterministica, invece,
produce un danno, che si può vedere con un calcolo a mano, senza eseguire nessun
programma.

Consideriamo una serie formata da una retta più una scossa casuale al giorno,
$x_t = a + bt + \varepsilon_t$: il valore di oggi è il punto della retta
corrispondente a oggi, più la scossa di oggi. Sottraiamo ora il valore di ieri:

$$
\nabla x_t = b + \varepsilon_t - \varepsilon_{t-1} .
$$

Della retta resta soltanto la pendenza $b$, che è costante (i $10$ dell'esempio
precedente), e accanto a essa resta *la scossa di oggi meno quella di ieri*.

Seguiamo una singola scossa, ad esempio quella di ieri. Nella differenza di
ieri compariva con il segno più; nella differenza di oggi compare con il segno
meno. La stessa scossa entra quindi in due giorni consecutivi, una volta con un
segno e una volta con l'altro. Se la scossa di ieri è stata grande, e verso
l'alto, ieri ha spinto in alto anche la serie differenziata, e oggi la spinge
verso il basso. Lo stesso vale per ogni scossa, quindi nella serie
differenziata a un valore alto tende a seguire un valore basso. È una
regolarità che nella serie di partenza non c'era, e che ha prodotto la
differenziazione stessa. Un modello stimato sulla serie differenziata cercherà
di spiegarla.

L'altro trattamento si chiama **detrendizzazione**: si stima la retta che segue
la tendenza e di ogni punto si conserva soltanto lo scarto da quella retta. È
esattamente ciò che faceva il codice
dell’{doc}`apertura </SerieTemporali/overview>` con `polyfit` e `polyval`. Il
confronto fra i due trattamenti si fa su venti serie costruite allo stesso modo,
ciascuna di trecento punti: una retta con una scossa casuale al giorno.

```python
import numpy as np

def somiglianza(v):
    """Quanto un valore somiglia al precedente: un numero fra -1 e +1."""
    v = v - v.mean()
    return float(v[1:] @ v[:-1] / (v @ v))

t = np.arange(300)
dopo_diff, dopo_retta, rapporti = [], [], []
for seme in range(20):
    rng = np.random.default_rng(seme)
    # Scossoni senza memoria propria, su una retta: e' il primo dei due casi.
    scossoni = rng.normal(0, 1, 300)
    serie = 0.5 * t + scossoni
    retta = np.polyval(np.polyfit(t, serie, 1), t)
    differenziata = np.diff(serie)
    dopo_diff.append(somiglianza(differenziata))
    dopo_retta.append(somiglianza(serie - retta))
    rapporti.append(differenziata.var() / scossoni.var())

for cura, v in (("differenziata", dopo_diff), ("tolta la retta", dopo_retta)):
    v = np.array(v)
    print(f"somiglianza fra giorni vicini, {cura:14s} {v.mean():+.2f}"
          f"   (le venti serie da {v.min():+.2f} a {v.max():+.2f})")
print(f"scarti al quadrato della differenziata, in volte quelli"
      f" degli scossoni   {np.mean(rapporti):.2f}")
```

```text
somiglianza fra giorni vicini, differenziata  -0.50   (le venti serie da -0.59 a -0.41)
somiglianza fra giorni vicini, tolta la retta -0.01   (le venti serie da -0.17 a +0.13)
scarti al quadrato della differenziata, in volte quelli degli scossoni   2.02
```

La prima riga traduce in cifre l'effetto appena descritto. La misura stampata
sta fra $-1$ e $+1$: $+1$ vuol dire che due giorni consecutivi si muovono
sempre insieme, $0$ che non hanno alcun legame, e $-1$ che uno sale ogni volta
che l'altro scende. Mezzo punto sotto zero indica quindi un legame negativo
marcato. La seconda riga mostra che, togliendo la retta, non resta invece alcun
legame.

La terza riga dice che la varianza della serie differenziata, cioè la media dei
quadrati dei suoi scarti, è il doppio di quella delle scosse da cui è formata:
ogni giorno della serie differenziata contiene due scosse invece di una. Il
calcolo si verifica a mano. Il quadrato di $\varepsilon_t - \varepsilon_{t-1}$ è
$\varepsilon_t^2 - 2\,\varepsilon_t\varepsilon_{t-1} + \varepsilon_{t-1}^2$; in
media il primo e l'ultimo termine valgono una varianza ciascuno, mentre il
doppio prodotto vale zero, perché due scosse indipendenti hanno lo stesso segno
con la stessa frequenza con cui hanno segno opposto. Il $2$ è esatto per le
varianze del processo; sulle venti serie misurate diventa il $2{,}02$ della
terza riga.

Lo stesso $2$ spiega anche il $-0{,}50$ della prima riga. Due giorni consecutivi
della serie differenziata hanno in comune una sola scossa, che nell'uno entra
con il segno più e nell'altro con il segno meno. La loro covarianza vale quindi
meno una varianza, e divisa per la varianza di un giorno, che contiene due
varianze, dà esattamente $-1/2$.

Il valore $-0{,}50$ dipende però da un'ipotesi: che intorno alla retta ci sia un
rumore *senza memoria propria*, cioè che una scossa non influenzi la successiva.
Se invece le scosse si somigliano già fra loro, la differenziazione ne elimina
una parte, e il valore sale verso lo zero.

In sintesi, [le due operazioni non sono intercambiabili: ciascuna sbaglia nel
caso che l'altra risolve]{.pt-matita}.

Per la stagionalità si usa la **differenziazione stagionale** $\nabla_m x_t =
x_t - x_{t-m}$, dove $m$ è la lunghezza del ciclo (12 per dati mensili, 7 per
dati giornalieri con un andamento settimanale). Questa operazione sottrae a
ogni valore quello dello stesso periodo nel ciclo precedente, ad esempio a ogni
mese lo stesso mese dell'anno prima. Prima di stimare il modello si differenzia
quanto basta a rendere stazionaria la serie, e non di più. Differenziare una
volta di troppo è un errore vero e proprio, e ha un nome:
**sovradifferenziazione**. È lo stesso difetto della differenziazione applicata
a una retta: quando non c'è più niente da togliere, sottrarre il valore del
giorno prima non elimina alcuna tendenza, ma distribuisce soltanto ogni scossa
su due giorni.

Resta una domanda pratica: come si vede quanta memoria è rimasta in una serie, e
di che tipo? Lo mostrano due grafici a barre che chi analizza serie temporali
usa di continuo, l’**ACF** e la **PACF**.

`````{tab} Elementare

Ricopia la serie su un foglio trasparente e sposta la copia indietro di un
giorno: quanto si somigliano le due curve? Poi spostala di due giorni, poi di
tre. Le risposte, una per ogni spostamento, formano la funzione di
autocorrelazione (ACF), cioè un grafico a barre che dice quanto oggi somiglia a
ieri, all'altro ieri, e così via. Se le barre restano alte a lungo, la serie ha
una memoria lunga.

Questa misura, però, può ingannare. Se oggi somiglia a ieri e ieri somigliava
all'altro ieri, oggi somiglierà all'altro ieri *di riflesso*, anche senza un
legame diretto. La PACF (autocorrelazione parziale) elimina questo effetto a
catena: misura quanto oggi dipende dal valore di tre giorni fa *una volta tolto*
ciò che passa attraverso ieri e l'altro ieri. È la differenza fra «il nonno
somiglia al nipote» e «il nonno somiglia al nipote, tenuto conto del padre».

I due grafici si guardano insieme, perché nessuno dei due dice tutto, e insieme
dicono una cosa in più: il punto in cui le barre crollano di colpo indica fin
dove arriva la memoria. Crollare vuol dire rientrare nella fascia sottile
attorno allo zero, dove cadono le barre di una serie senza memoria. Una barra
isolata che sporge di poco, invece, non indica nulla, perché su venti barre è
più probabile che almeno una sporga per caso che nessuna. Diverso è il caso in
cui a sporgere, da sola ma di molto, è la prima barra: in una serie che dipende
direttamente soltanto da ieri, la PACF è fatta così.

La memoria può essere di due tipi. Il primo è la memoria dei valori: oggi fa
caldo perché ieri faceva caldo, e il caldo torna lentamente verso il normale.
Il secondo è la memoria delle sorprese: una gita che svuota la gelateria si fa
sentire ancora il giorno dopo, e poi più nulla, qualunque sia stato l'incasso
registrato nel frattempo. Ciascun tipo lascia la sua firma su un grafico
diverso. Se a crollare di colpo è la PACF, la serie ricorda i valori passati;
se è l'ACF, ricorda le sorprese passate. Questa lettura vale però con una
riserva: sulle serie reali le due firme si sovrappongono, e il metodo funziona
molto meno di quanto i manuali lascino sperare.

`````

`````{tab} Superiore

L’autocorrelazione al ritardo $k$ è definita come

$$
\rho_k = \frac{\gamma(k)}{\gamma(0)}
= \frac{\mathrm{Cov}(x_t,\, x_{t-k})}{\mathrm{Var}(x_t)},
$$

dove $\gamma(k)$ è l'autocovarianza; la successione $\{\rho_k\}$ è l'ACF. La
PACF $\phi_{kk}$ è invece la correlazione fra $x_t$ e $x_{t-k}$ una volta
rimossa la dipendenza lineare dai ritardi intermedi $x_{t-1},\dots,x_{t-k+1}$,
e coincide con l'ultimo coefficiente della regressione di $x_t$ sui primi $k$
ritardi, da $x_{t-1}$ a $x_{t-k}$. Le due funzioni guidano l'identificazione di
Box-Jenkins, perché hanno firme complementari: un processo AR($p$) ha la PACF
che si annulla dopo il ritardo $p$ e l'ACF che decade gradualmente, mentre un
processo MA($q$) ha l'ACF che si annulla dopo il ritardo $q$ e la PACF che
decade. Il punto in cui le barre «cadono nel rumore» suggerisce quindi gli
ordini $p$ e $q$ da provare {cite}`box2015time`. La regola vale però soltanto
per i processi puri. Quando le due memorie convivono, cioè in un ARMA, nessuna
delle due funzioni si annulla e la lettura dei grafici non permette di
decidere; per questo nella pratica gli ordini si scelgono stimando una griglia
di modelli, e non osservando un grafico.

L'espressione «nel rumore» ha una definizione precisa: indica la banda
$\pm z_{1-\alpha/2}/\sqrt{n}$, cioè $\pm 1{,}96/\sqrt{n}$ al 95%, in cui
cadrebbe un'autocorrelazione campionaria se il processo fosse rumore bianco ($n$
è il numero di osservazioni). L'ipotesi su cui la banda è costruita è che
l'intera serie sia rumore bianco, e non che l'autocorrelazione vera a quel
ritardo sia nulla. La differenza pesa proprio sui ritardi che l'identificazione
esamina. In un MA($q$), oltre il ritardo $q$ la varianza campionaria è
$\big(1 + 2\sum_{j=1}^{q}\rho_j^2\big)/n$, quindi la banda appropriata è più
larga; chi usa la banda stretta vede uscire barre che resterebbero dentro, e
sovrastima l'ordine. La banda appropriata è quella di Bartlett, che le librerie
mettono a disposizione.

La banda è poi puntuale, cioè valida per un ritardo alla volta: su venti
ritardi di rumore bianco puro, la probabilità che almeno una barra esca dalla
banda per caso supera il 50%. Una singola barra appena fuori dalla banda, a un
ritardo qualunque, non indica quindi nulla, ed è per questo che il test di
Ljung-Box, che chiude la procedura di Box e Jenkins, valuta tutte le
autocorrelazioni insieme invece che una alla volta.

`````

La {numref}`fig-acf-pacf-due-firme` mostra le due firme nei due casi da
manuale.

```{figure} ../figures/acf-pacf-due-firme.svg
:name: fig-acf-pacf-due-firme
:alt: "Quattro grafici a barre, due righe per due colonne, con il ritardo in ascissa da uno a dodici e l’autocorrelazione in ordinata. Ogni pannello ha una fascia chiara attorno allo zero, dentro cui una barra non è distinguibile dal caso. Riga di sopra, una serie AR(1) di 400 giorni: nella sua ACF la prima barra vale 0,64 e le seguenti scendono gradualmente restando fuori dalla fascia per parecchi ritardi; nella sua PACF sporge la sola prima barra, 0,64, e tutte le altre stanno dentro la fascia. Riga di sotto, una serie MA(1): nella sua ACF sporge la prima barra, 0,42, e poi soltanto quella al ritardo 7, che vale 0,15 e sporge per puro caso; nella sua PACF le barre si alternano di segno e scendono gradualmente. Le due firme sono specularmente scambiate."
:width: 100%

Quattrocento giorni simulati con regole note, e le due firme scambiate: la
serie che ricorda i valori passati ha la PACF che crolla subito, quella che
ricorda le scosse passate ha l'ACF che crolla subito. Dentro la fascia chiara
una barra non si distingue dal caso. In basso a sinistra una barra ne esce
comunque, al settimo ritardo, dove la serie non ha niente da ricordare: per
questo una barra isolata che esce di poco non basta, e si guarda la forma
dell'insieme.
```

## Autoregressione: AR($p$)

Il modello più naturale per una serie con memoria afferma che il prossimo valore
è una combinazione dei valori immediatamente precedenti, più una scossa casuale.

`````{tab} Elementare

Domani la temperatura sarà simile a quella di oggi, con una correzione. Se oggi
fa più caldo della media di stagione, è probabile che anche domani la
temperatura sia sopra la media, ma un po’ meno: il caldo torna lentamente verso
il normale. Un modello autoregressivo descrive questo comportamento: prende gli
ultimi valori, moltiplica ciascuno per un peso, li somma e aggiunge una piccola
parte imprevedibile. «Autoregressivo» vuol dire che la serie fa da predittore *a
sé stessa*, cioè usa il proprio passato e non variabili esterne.

Il numero di valori passati che il modello usa si chiama **ordine**, e si indica
con la lettera $p$ fra parentesi nel nome del modello: AR($p$) è un modello
autoregressivo che guarda indietro di $p$ giorni. Un AR(1) usa soltanto il
valore di ieri; un AR(2) usa quelli di ieri e dell'altro ieri. Più valori
passati includi, più si allunga la memoria del modello, ma più parametri devi
stimare da una serie che ha comunque una lunghezza limitata.

`````

`````{tab} Superiore

Un processo autoregressivo di ordine $p$, indicato con AR($p$), è definito da

$$
x_t = c + \phi_1 x_{t-1} + \phi_2 x_{t-2} + \dots + \phi_p x_{t-p} + \varepsilon_t,
$$

dove $\phi_1,\dots,\phi_p$ sono i coefficienti autoregressivi, $c$ è una
costante e $\varepsilon_t$ è rumore bianco, cioè una successione a media nulla,
con varianza $\sigma^2$ costante e incorrelata nel tempo. La parte prevedibile è
$c + \sum_{i=1}^p \phi_i x_{t-i}$. Per chiamarla *valore atteso condizionato* al
passato serve però un'ipotesi più forte dell'incorrelazione, cioè che la scossa
di oggi non sia prevedibile da ciò che è accaduto prima. Con la sola
incorrelazione quella quantità è la migliore previsione lineare, che è una
garanzia più debole.

I coefficienti devono soddisfare una condizione, espressa sul **polinomio
autoregressivo** $\phi(z) = 1 - \phi_1 z - \dots - \phi_p z^p$: le sue radici
devono stare fuori dal cerchio unitario. Scritta così, la condizione garantisce
la stazionarietà *e* la causalità, cioè la possibilità di scrivere il processo
in funzione delle sole scosse passate, che è ciò che serve per prevedere; per la
sola stazionarietà basterebbe che nessuna radice cadesse sul cerchio. La
convenzione va però controllata, perché è una fonte classica di errori: chi
scrive il polinomio nell'altra forma, $z^p - \phi_1 z^{p-1} - \dots - \phi_p$,
richiede che le radici stiano dentro il cerchio, ed esprime esattamente la
stessa condizione. Per l'AR(1) tutto questo si riduce a $|\phi_1| < 1$. In quel
caso la media di lungo periodo è $\mu = c/(1-\phi_1)$, e la serie vi ritorna
dopo ogni scossa.

`````

Vediamo con i numeri come funziona un AR(1). La regola afferma che il
valore di domani è una quota fissa più una frazione del valore di oggi, più una
scossa casuale. In simboli, $x_t = c + \phi\,x_{t-1} + \varepsilon_t$, dove $c$
è la quota fissa, $\phi$ la frazione e $\varepsilon_t$ la scossa. Scegliamo
$c = 4$ e $\phi = 0{,}6$: del valore di ieri resta il 60%, e ogni giorno si
aggiungono 4 unità.

Dove andrebbe, col passare del tempo, una serie costruita così, se le scosse
cessassero? Si avvicinerebbe a un valore che non cambia più, cioè al valore per
cui «il 60% di sé stesso più 4» restituisce quel valore. Indichiamo questo
valore con $\mu$, la lettera con cui in statistica si indica una media. La
condizione si scrive $\mu = 0{,}6\,\mu + 4$, cioè $0{,}4\,\mu = 4$, da cui $\mu
= 10$. È la **media di lungo periodo**, che in generale vale $c/(1-\phi)$.

Partiamo da un valore alto, $x_0 = 20$, e seguiamo soltanto la parte
prevedibile, ponendo a zero il rumore ($\varepsilon_t = 0$):

$$
\begin{aligned}
x_1 &= 4 + 0{,}6 \cdot 20 = 16, \\
x_2 &= 4 + 0{,}6 \cdot 16 = 13{,}6, \\
x_3 &= 4 + 0{,}6 \cdot 13{,}6 = 12{,}16.
\end{aligned}
$$

La serie scende $20 \to 16 \to 13{,}6 \to 12{,}16$, e a ogni passo si avvicina
a $10$: è il **rientro verso la media** (in inglese *mean reversion*). Il
rientro avviene finché la frazione $\phi$ è compresa fra $-1$ e $+1$, cioè
finché $|\phi| < 1$ (le due barre verticali indicano il valore assoluto, il
numero preso senza segno). [Se la frazione valesse esattamente $1$, ogni giorno
ripartirebbe dal valore raggiunto il giorno prima, e niente richiamerebbe la
serie indietro]{.pt-matita}: è la tendenza stocastica della passeggiata
aleatoria. Oltre $1$ il comportamento cambia ancora e diventa esplosivo: ogni
scossa viene amplificata a ogni passo, la serie diverge e nessuna
differenziazione la riporta sotto controllo. Nella realtà il rumore disturba
continuamente la discesa, ma la spinta di fondo resta sempre diretta verso
$\mu$.

## Da AR ad ARIMA: media mobile, integrazione, stagionalità

L'AR descrive soltanto una parte della memoria di una serie. L'altra parte
riguarda le scosse passate invece dei valori passati, ed è descritta dal
modello a **media mobile**, in sigla MA. In questo campo, però, l'espressione
«media mobile» indica due cose diverse. La prima, la più comune, è il modo più
semplice di lisciare un grafico: si sostituisce ogni valore con la media dei
valori vicini, in modo che le oscillazioni si attenuino e resti visibile
l'andamento di fondo. È anche il modo più rapido per estrarre la tendenza di
una serie, e per questo il nome ricorre spesso. La seconda è il modello MA, che
combina le scosse e non i valori, con pesi che non devono sommare a uno. Nel
seguito «media mobile», senza altre precisazioni, indica il modello.

`````{tab} Elementare

Una gita scolastica svuota la gelateria; uno sciopero blocca i voli. L'effetto
di un evento imprevisto non si esaurisce il giorno stesso: si fa sentire ancora
l'indomani, un po’ meno il giorno dopo, e poi svanisce. Un modello a media
mobile descrive questo andamento: l'incasso di oggi è il livello normale, più la
sorpresa di oggi, più l'eco delle sorprese degli ultimi giorni. Il peso dell'eco
di ciascun giorno passato è un numero che si stima dai dati, e non una regola
fissata in anticipo.

Nessuno, però, misura le sorprese. Nel registro della gelateria ci sono
soltanto gli incassi, e la sorpresa di ieri si ricostruisce a posteriori, come
incasso effettivo meno incasso atteso. Questa ricostruzione funziona finché
l'eco di una sorpresa pesa meno della sorpresa stessa. In quel caso un errore
commesso nel ricostruire la sorpresa di un giorno conta meno il giorno dopo, e
col passare dei giorni si spegne. Se invece l'eco pesa più della sorpresa, ogni
errore si ingrandisce di giorno in giorno, e presto le sorprese ricostruite non
hanno più nulla a che vedere con quelle vere: il modello è scritto
correttamente, ma senza le sorprese non riesce a prevedere.

Chiedi al modello l'incasso di domani e di dopodomani: l'eco delle sorprese di
ieri e di oggi è ancora presente, e il modello la usa. Delle sorprese che devono
ancora accadere, invece, non sa nulla, e non prova a indovinarle: le pone uguali
a zero, perché in media non spostano l'incasso né in su né in giù. Chiedi ora
l'incasso di venerdì prossimo. A quella data non resta più l'eco di nessuna
sorpresa passata, restano soltanto le sorprese future poste a zero, e la
risposta è l'incasso di un giorno normale, lo stesso numero per tutti i giorni
successivi. Sul grafico la previsione diventa una linea piatta, all'altezza del
livello medio degli incassi che il modello ha stimato dal registro: da venerdì
in poi il modello risponde ciò che chiunque risponderebbe guardando la media. Il
modello non si è guastato. [Ha esaurito la memoria, che dura tanti giorni quanti
gli si è detto di farla durare]{.pt-matita}.

Per arrivare a venerdì con una previsione utile bisogna chiedere al modello due
giorni alla volta, e fornirgli gli incassi veri appena arrivano, così che ogni
volta riparta da dati reali. Questo funziona per chi prevede la settimana giorno
per giorno, mentre i giorni passano. Non serve invece a chi deve consegnare oggi
la previsione di venerdì, perché l'incasso di mercoledì non è ancora noto.

Le due memorie, quella dei valori (l'AR) e quella delle sorprese (l'MA), si
possono usare insieme, e allora la linea piatta scompare. La memoria dei valori
non si esaurisce di colpo ma si spegne lentamente, e la previsione si avvicina
al giorno normale senza mai raggiungerlo.

Le serie reali, poi, quasi mai oscillano attorno a un valore fisso, e allora
prima si rende stazionaria la serie e poi si modella ciò che resta. Per una
serie che si muove a caso il procedimento è la differenziazione già incontrata,
cioè la sostituzione di ogni valore con la sua variazione rispetto al giorno
prima. Quando invece la tendenza è deterministica, la retta si toglie prima,
fuori dal modello. L'insieme si chiama **ARIMA**, il modello principale di Box e
Jenkins, e la sigla elenca le tre componenti: **AR** la memoria dei valori,
**I** (*integrated*) la differenziazione, **MA** la memoria delle sorprese. Il
modello richiede tre numeri (quanti valori passati usare, quante volte
differenziare la serie, per quanti giorni far durare l'eco delle sorprese), che
i manuali scrivono in quest'ordine fra parentesi: ARIMA($p,d,q$).

Se la serie ha anche una stagionalità, lo stesso procedimento si ripete sul
calendario, e dicembre si confronta con il dicembre dell'anno prima: è la
variante **SARIMA**, dove la S sta per *seasonal*, cioè stagionale. Un SARIMA,
però, segue un solo calendario: per una gelateria che ha insieme il ciclo della
settimana e quello dell'anno, cioè il sabato e l'estate, un SARIMA ne
rappresenta uno e trascura l'altro.

`````

`````{tab} Superiore

Il modello a media mobile MA($q$) è definito da

$$
x_t = \mu + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \dots + \theta_q \varepsilon_{t-q},
$$

dove $\varepsilon_{t-i}$ sono le scosse casuali dei passi precedenti e
$\theta_1,\dots,\theta_q$ i loro pesi: una scossa di oggi continua a influire
sulla serie per $q$ passi, e poi il suo effetto si esaurisce.

Come per l'AR, anche per l'MA esiste una condizione sui coefficienti, che però
ha un'altra funzione. Si chiama **invertibilità** e richiede che le radici di
$1 + \theta_1 z + \dots + \theta_q z^q$ stiano fuori dal cerchio unitario
($|\theta_1| < 1$ per l'MA(1)). Non serve a garantire la stazionarietà, che un
MA possiede comunque, essendo una somma finita di scosse a varianza costante:
serve per due altre ragioni, entrambe concrete. La prima è che senza
invertibilità il modello non è identificato: $\theta$ e $1/\theta$ producono la
stessa autocorrelazione ($\rho_1 = \theta/(1+\theta^2)$ vale $0{,}40$ sia per
$\theta = 0{,}5$ sia per $\theta = 2$), quindi la stessa ACF, e dunque due
processi che ACF e PACF non distinguono. La seconda è che solo con
l'invertibilità le scosse passate $\varepsilon_{t-i}$, che nessuno osserva,
coincidono con le innovazioni e si possono ricostruire dai valori passati, cioè
la previsione si scrive direttamente in funzione dei dati. L'invertibilità
fornisce anche un indizio utile: quando una serie è stata sovradifferenziata,
il $\theta$ stimato finisce a $-1$ o molto vicino, cioè sul bordo della regione
di invertibilità.

Le scosse passate si ricostruiscono per prevedere, e la previsione rivela un
limite dell'MA($q$) che si incontra al primo utilizzo. La previsione a
orizzonte $h$ è la migliore previsione lineare di $x_{T+h}$ dato tutto il
passato fino all'ultimo istante osservato, che indichiamo con $T$; questo $T$ è
un indice, e non va confuso con il trend-ciclo $T_t$ della decomposizione. Le
scosse future non sono correlate con niente di ciò che si è osservato e
contribuiscono con zero, mentre quelle passate, che si ricostruiscono dai dati,
restano. Ciò che rimane è

$$
\hat{x}_{T+h} = \mu + \sum_{i=h}^{q} \theta_i\, \varepsilon_{T+h-i} ,
$$

dove $\mu$ è il livello medio attorno a cui la serie oscilla. La somma parte da
$i = h$ perché solo per $i \geq h$ l'istante $T+h-i$ cade in $T$ o prima, cioè
solo quelle scosse sono già avvenute; e termina in $i = q$ perché oltre
$q$ il modello non ha più pesi. Appena $h > q$ l'estremo inferiore supera quello
superiore, la somma è vuota e la previsione vale $\mu$ per tutti gli orizzonti
successivi. Si ottiene così una retta orizzontale, che coincide, a meno del modo
in cui si stima $\mu$, con la previsione che risponde sempre il livello medio
della serie. [Un MA(2) interrogato su cinquanta passi ne fornisce due
informativi e quarantotto sulla linea piatta]{.pt-matita}, e quei quarantotto
valori indicano soltanto che il modello ha esaurito la memoria che gli è stata
assegnata.

Il rimedio consiste nel chiedere al modello non più di $q$ passi alla volta, e
funziona quando i dati arrivano prima della previsione successiva. La seconda
coppia di passi si chiede quando le osservazioni vere della prima sono già
disponibili, e così l'orizzonte torna ogni volta a uno. È la stessa origine
mobile con cui la
{doc}`sezione sulla validazione </SerieTemporali/validazione-e-feature>` valuta
un modello, usata qui per prevedere. Chi invece deve fornire oggi i cinquanta
passi futuri non ha rimedi: con un MA($q$) quell'orizzonte resta scoperto, e il
limite appartiene al modello.

Questa regola vale per l'MA puro e non per l'ARMA, che unisce le due memorie: in
un ARMA($p,q$) causale, oltre $q$ passi la parte autoregressiva continua ad
agire, e la previsione tende a $\mu$ in modo geometrico, senza raggiungerlo mai.
Con una differenziazione ($d = 1$) la previsione di lungo periodo tende a un
valore costante, e tende invece a una retta inclinata se al modello si aggiunge
una costante o se si differenzia due volte {cite}`hyndman2021forecasting`. Chi
applica all'ARIMA la regola della linea piatta arriva quindi a una conclusione
falsa.

Unendo le due idee si ottiene l’**ARMA($p,q$)**, che spiega il valore attuale
con $p$ valori passati e $q$ errori passati. L'ARMA si applica soltanto a serie
stazionarie, e le serie reali quasi mai lo sono. La soluzione di Box e Jenkins
consiste nell'incorporare la differenziazione nel modello stesso, e il risultato
è l’ARIMA($p,d,q$) {cite}`box2015time`. Le tre lettere indicano:

- AR($p$), l'ordine autoregressivo, cioè quanti valori passati entrano nel
  modello;
- I($d$), *integrated*, cioè quante volte si differenzia la serie per renderla
  stazionaria ($d=1$ basta per una passeggiata aleatoria, con o senza deriva;
  $d=2$ serve quando anche la pendenza varia in modo casuale);
- MA($q$), l'ordine a media mobile, cioè quanti errori passati entrano nel
  modello.

In pratica si differenzia la serie $d$ volte, si stima un ARMA($p,q$) sul
risultato e lo si «reintegra», cioè si sommano le differenze a partire
dall'ultimo valore osservato, per tornare alla scala originale. La
differenziazione è il trattamento adatto a una tendenza che varia a caso; se la
tendenza è deterministica, cioè una retta nel tempo, si stima la retta (oppure
si inserisce $t$ fra i regressori) e l'ARMA si stima sui residui. I parametri
$(c, \phi_i, \theta_j, \sigma^2)$ si stimano per massima verosimiglianza
gaussiana. Per un AR puro, condizionando ai primi $p$ valori, la stima coincide
con quella dei minimi quadrati, cioè con la regressione con cui si stima a mano
un AR(1) nell'esempio in NumPy. Con una parte MA la verosimiglianza non è più
quadratica nei $\theta_j$: si calcola con il filtro di Kalman dello stato
nascosto, e va massimizzata per via numerica. L'ottimizzatore può fermarsi
prima di raggiungere la convergenza, e l'AIC di una stima non giunta a
convergenza non è confrontabile con quello degli altri modelli.

Quando la serie ha una stagionalità marcata si aggiunge un secondo blocco di
termini, che agiscono al ritardo stagionale $m$: è il
SARIMA($p,d,q$)($P,D,Q$)$_m$, dove le lettere maiuscole $P,D,Q$ sono gli ordini
*stagionali* della parte AR, della differenziazione e della parte MA, e $m$ è la
lunghezza del ciclo. Per una serie mensile con trend e stagionalità annuale il
punto di partenza canonico ha un nome e una storia: è il
SARIMA$(0,1,1)(0,1,1)_{12}$ sul logaritmo, che Box e Jenkins costruirono per i
passeggeri aerei degli anni 1949-60 e che da allora si chiama *modello
airline*. Il modello combina quattro elementi già visti singolarmente: il
logaritmo per le oscillazioni che crescono con il livello, la differenza fra un
mese e il precedente per la tendenza di fondo, quella fra un mese e lo stesso
mese dell'anno prima per il ciclo, e un solo termine di memoria delle scosse su
ciascuna delle due scale. Conviene partire da questo modello e aggiungere
termini solo se servono, piuttosto che partire da un modello completo e
toglierne.

Il SARIMA, però, gestisce un solo periodo. Su dati giornalieri con due
stagionalità sovrapposte, la settimana e l'anno, si passa a una regressione sui
termini di Fourier, che la
{doc}`sezione su validazione e feature </SerieTemporali/validazione-e-feature>`
include fra le feature, con un ARIMA sugli errori, oppure ai modelli additivi
come Prophet {cite}`hyndman2021forecasting`.

`````

### In pratica: dopo due passi un MA(2) smette di prevedere

La linea piatta si può osservare direttamente, senza aspettare di incontrarla su
dati reali. Si genera una serie da un MA(2) con pesi noti, si stima il modello e
gli si chiedono sei passi di previsione. Poi si confrontano tre modi di coprire
quaranta passi: tutti in una volta, due passi alla volta, e la linea di base che
risponde sempre il livello medio. Le serie sono dodici, perché un rapporto
misurato una sola volta non è affidabile. Il confronto si fa serie per serie, in
modo che a decidere sia la differenza all'interno di ciascuna serie e non il
caso, che può aver reso quelle dodici serie più o meno irregolari.

```python
import numpy as np
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.tsa.arima.model import ARIMA

# Un MA(2) con eco marcata: l'urto di oggi si sente per due passi, poi basta.
processo = ArmaProcess(ar=np.r_[1], ma=np.r_[1, 0.9, 0.7])

rng = np.random.default_rng(0)
serie = processo.generate_sample(nsample=300, distrvs=rng.standard_normal)
stimato = ARIMA(serie, order=(0, 0, 2)).fit()
media = stimato.params[stimato.param_names.index("const")]

print(f"livello medio stimato: {media:+.3f}")
for h, y in enumerate(stimato.forecast(steps=6), start=1):
    print(f"   h = {h}   previsione = {y:+.3f}   "
          f"scarto dal livello medio = {abs(y - media):.0e}")

# Tre modi di coprire quaranta passi, sulle stesse dodici serie.
colpo, piatta, finestra = [], [], []
for seme in range(12):
    rng = np.random.default_rng(seme)
    s = processo.generate_sample(nsample=340, distrvs=rng.standard_normal)
    passato, futuro = s[:300], s[300:]
    fit = ARIMA(passato, order=(0, 0, 2)).fit()
    mu = fit.params[fit.param_names.index("const")]
    colpo.append(np.mean((futuro - fit.forecast(steps=len(futuro))) ** 2))
    piatta.append(np.mean((futuro - mu) ** 2))            # la linea di base
    stato, pezzi = fit, []
    for i in range(0, len(futuro), 2):                    # due passi per volta
        pezzi.extend(stato.forecast(steps=2))
        stato = stato.append(futuro[i:i + 2], refit=False)  # rientrano i veri
    finestra.append(np.mean((futuro - np.array(pezzi)) ** 2))

colpo, piatta, finestra = map(np.array, (colpo, piatta, finestra))
print("\nerrore quadratico medio su 40 passi, 12 serie:")
for etichetta, v in (("tutto in un colpo solo", colpo),
                     ("sempre il livello medio", piatta),
                     ("due passi per volta", finestra)):
    print(f"   {etichetta:24s} {v.mean():.2f}")
v = 1 + 0.9 ** 2 + 0.7 ** 2                 # varianza del processo
guadagno = ((v - 1) + (v - (1 + 0.9 ** 2))) / 40
print(f"   (a parametri noti i due passi utili valgono {guadagno:.3f} su 40)")
print("\nscarto appaiato rispetto alla linea piatta (negativo = meglio):")
for nome, misura in (("tutto in un colpo solo", colpo),
                     ("due passi per volta", finestra)):
    d = misura - piatta
    print(f"   {nome:24s} {d.mean():+.2f} +/- "
          f"{d.std(ddof=1) / np.sqrt(len(d)):.2f}"
          f"   meglio in {int((d < 0).sum())} serie su 12")
```

```text
livello medio stimato: -0.092
   h = 1   previsione = -0.150   scarto dal livello medio = 6e-02
   h = 2   previsione = +0.544   scarto dal livello medio = 6e-01
   h = 3   previsione = -0.092   scarto dal livello medio = 0e+00
   h = 4   previsione = -0.092   scarto dal livello medio = 0e+00
   h = 5   previsione = -0.092   scarto dal livello medio = 0e+00
   h = 6   previsione = -0.092   scarto dal livello medio = 0e+00

errore quadratico medio su 40 passi, 12 serie:
   tutto in un colpo solo   2.45
   sempre il livello medio  2.49
   due passi per volta      1.49
   (a parametri noti i due passi utili valgono 0.045 su 40)

scarto appaiato rispetto alla linea piatta (negativo = meglio):
   tutto in un colpo solo   -0.04 +/- 0.01   meglio in 10 serie su 12
   due passi per volta      -0.99 +/- 0.18   meglio in 12 serie su 12
```

Il primo gruppo di righe riguarda il modello stimato su una sola serie. I primi
due passi hanno una previsione propria; dal terzo in poi la previsione coincide
con il livello medio stimato, e lo scarto stampato è zero: è la linea piatta.

Il secondo gruppo confronta, sulle dodici serie, i tre modi di coprire quaranta
passi. La misura è l'errore quadratico medio (MSE), cioè la media dei quadrati
degli errori: il quadrato tratta allo stesso modo gli errori per eccesso e per
difetto, e pesa di più quelli grandi. Un valore più basso è migliore, e il
numero ha senso solo nel confronto con un altro. Chiedere all'MA(2) tutti e
quaranta i passi in una volta dà $2{,}45$; rispondere sempre con il livello
medio, cioè non usare affatto il modello, dà $2{,}49$. La differenza è minima,
e la riga fra parentesi ne spiega l'origine: è dovuta ai due passi utili su
quaranta, che a parametri noti valgono $0{,}045$. [Una previsione di quaranta
passi ottenuta da un MA(2) coincide, per il novantacinque per cento, con la
linea di base]{.pt-matita}. Chiedere i passi due alla volta, fornendo al
modello i valori veri man mano che arrivano, cambia invece il risultato in modo
netto: l'errore scende a $1{,}49$, due quinti in meno.

Il terzo gruppo dice se queste differenze sono reali o dovute al caso. Per ogni
serie si sottrae l'errore della linea piatta da quello del modello, ottenendo
lo scarto appaiato (un valore negativo vuol dire che il modello ha fatto
meglio), e se ne calcola la media sulle dodici serie. Il numero dopo il `+/-` è
l'errore standard di quella media, cioè una misura di quanto la media
varierebbe ripetendo la prova su altre dodici serie. Di norma uno scarto si
considera significativo solo se è grande almeno il doppio del suo margine. Lo
scarto della previsione in una volta sola, $-0{,}04$ contro un margine di
$0{,}01$, è piccolo ma sistematico, perché il modello fa meglio in dieci serie
su dodici. Quello della previsione fatta due passi alla volta, $-0{,}99$ contro
$0{,}18$, è grande e sistematico, perché il modello fa meglio in tutte e
dodici. Nessuna delle due conclusioni si sarebbe potuta trarre guardando una
sola serie.

## Scegliere l'ordine, e poi verificare i residui

Un ARIMA è definito da tre ordini, scritti fra parentesi: $p$ (quanti valori
passati), $d$ (quante volte si differenzia la serie) e $q$ (per quanti giorni
dura l'eco delle scosse). Resta la domanda pratica che si pone chiunque abbia
davanti una serie: quali valori scegliere per i tre ordini, e come verificare
che il modello ottenuto sia adeguato? La risposta è una procedura in tre fasi,
che vale per tutti i modelli di questa famiglia, dal più semplice al SARIMA con
più termini.

`````{tab} Elementare

**Prima fase: rendere stazionaria la serie.** Se la serie segue una retta, si
toglie la retta; se si muove a caso, si sostituisce ogni valore con la
variazione rispetto al giorno prima. Per decidere se la serie è già stazionaria
ci sono due esami, chiamati ADF e KPSS, che vanno letti insieme perché partono
da sospetti opposti. L'ADF parte dal sospetto che la serie *non* sia stazionaria
e chiede ai dati di smentirlo; il KPSS parte dal sospetto contrario. Lo stesso
esito, quindi, ha un significato opposto nei due esami, e per leggerli
correttamente si guarda se concordano. Da questa fase si ricava già uno dei tre
ordini, quello centrale, che dice quante volte si è differenziata la serie.

**Seconda fase: scegliere gli altri due ordini.** Il procedimento dei manuali
prevede di leggerli dai due grafici a barre, l'ACF e la PACF. Funziona sui casi
da libro di testo, ma quasi mai sulle serie reali: quando sono presenti insieme
la memoria dei valori e quella delle sorprese, entrambi i grafici scendono
lentamente e non permettono di leggere nulla.

Si procede allora in modo sistematico, provando tutte le combinazioni entro un
limite ragionevole. Si tratta di pochi modelli, e il computer li stima tutti in
qualche secondo. Poi si sceglie con un criterio che tiene conto di due aspetti
insieme: quanto bene il modello spiega i dati, e quanti parametri ha dovuto
usare per riuscirci. Il secondo aspetto conta quanto il primo. Aggiungere
parametri migliora sempre l'aderenza ai dati disponibili, quindi senza una
penalità si finirebbe per scegliere ogni volta il modello più grande, e questo
è il modo classico di imparare a memoria i dati invece della regola che li ha
prodotti.

**Terza fase: esaminare gli errori.** Scelto il modello, il lavoro non è
finito. Questa fase, che quasi tutti saltano, è l'unica che dice se il modello
è *adeguato*. Un modello adeguato ha estratto dalla serie tutta la regolarità
che questa conteneva, quindi ciò che resta, cioè la differenza fra valori
previsti e osservati, deve essere indistinguibile dal caso. Se negli errori si
vede ancora una regolarità, il modello se l'è lasciata sfuggire e va cambiato.
Se non si vede nulla, il modello supera la prova, che però dice meno di quanto
sembri: con questi dati non è emersa alcuna regolarità, ma ciò non esclude che
ne esistano.

[Un modello sbagliato si riconosce dai suoi errori, non dalle sue
previsioni]{.pt-matita}: le previsioni sembrano sempre plausibili, mentre gli
errori mostrano dove il modello ha sbagliato.

`````

`````{tab} Superiore

La procedura è quella di Box e Jenkins nella forma in uso oggi, e si articola in
tre passi.

**1. Rendere stazionaria la serie.** Si eseguono i test, si toglie ciò che serve
e si fissa $d$ (e $D$ per la parte stagionale). Sovradifferenziare è un errore,
e lascia segni riconoscibili: introduce un'autocorrelazione negativa artificiale
al ritardo 1 e, se la serie $x_t$ che si differenzia ha $\rho_1 < 1/2$, ne
aumenta la varianza, perché $\mathrm{Var}(\nabla x_t) = 2\gamma(0)(1-\rho_1)$,
dove $\gamma(0)$ e $\rho_1$ si riferiscono a $x_t$. Se la parte rimasta era
rumore bianco, i valori sono esatti:
$\nabla\varepsilon_t = \varepsilon_t - \varepsilon_{t-1}$ è un MA(1) con
$\theta = -1$, quindi la serie differenziata ha
$\rho_1 = \theta/(1+\theta^2) = -0{,}5$ e varianza doppia. La
sovradifferenziazione si riconosce anche dal $\theta$ stimato, che finisce sul
bordo della regione di invertibilità.

I test di stazionarietà più usati sono due, e vanno letti insieme. L’**ADF**
(Dickey-Fuller aumentato) ha come ipotesi nulla «c'è una radice unitaria»,
quindi un $p$-value basso indica una serie *stazionaria*. Deriva dal test di
Dickey e Fuller del 1979 {cite}`dickey1979distribution`, che Said e Dickey
estesero nel 1984 alle serie con una parte a media mobile di ordine ignoto
{cite}`said1984testing`. Il **KPSS** (Kwiatkowski, Phillips, Schmidt e Shin,
1992 {cite}`kwiatkowski1992testing`) ha come ipotesi nulla «la serie è
stazionaria», quindi un $p$-value basso indica una serie *non stazionaria*. Il
KPSS ha dunque lo stesso verso del test di Ljung-Box del passo 3 (si spera di
non rifiutare), mentre l'ADF ha il verso contrario, e applicare a un test la
regola dell'altro è l'errore più facile da commettere con questi strumenti.
Usati in coppia, i due test danno quattro esiti e non due: concordi in un
senso, concordi nell'altro, e i due casi di disaccordo. Se nessuno dei due
rifiuta, i dati disponibili non bastano a decidere; se rifiutano entrambi, la
serie non è descritta bene da nessuna delle due ipotesi, come accade quando
contiene un cambio di livello. In tutti e due i casi conviene esaminare il
grafico.

L'ADF stima con i minimi quadrati la regressione

$$
\nabla x_t = a + b\,t + \omega\, x_{t-1} + \sum_{i=1}^{L} \zeta_i\, \nabla x_{t-i} + \varepsilon_t ,
$$

dove $\omega$ è il coefficiente su cui si decide (per un AR(1) vale $\phi - 1$,
quindi $\omega = 0$ corrisponde alla radice unitaria), mentre le $L$ differenze
ritardate, con i coefficienti $\zeta_i$, rendono il test «aumentato» e assorbono
l'autocorrelazione dei residui. L'ipotesi nulla è $\omega = 0$ contro
l'alternativa $\omega < 0$. La statistica è il rapporto $t$ di $\hat\omega$, ma
non segue una distribuzione di Student, perché sotto l'ipotesi nulla il
regressore $x_{t-1}$ non è stazionario. I valori critici e il $p$-value si
ricavano quindi dalle tabelle di Dickey e Fuller, nella versione di MacKinnon
usata da `statsmodels`. Il verdetto dipende anche dai termini deterministici
inclusi nella regressione: la sola costante $a$ corrisponde alla specificazione
`regression="c"`, la costante con il trend $b\,t$ a `"ct"`. Riprendiamo le venti
serie di prova usate per la differenziazione, formate da una retta più rumore,
che non hanno alcuna radice unitaria.

```python
import numpy as np
from statsmodels.tsa.stattools import adfuller

t = np.arange(300)
solo_costante, con_trend = [], []
for seme in range(20):
    rng = np.random.default_rng(seme)
    serie = 0.5 * t + rng.normal(0, 1, 300)      # le stesse venti di prima
    solo_costante.append(adfuller(serie, regression="c")[1])
    con_trend.append(adfuller(serie, regression="ct")[1])
print(f"ADF con la sola costante:  p medio {np.mean(solo_costante):.2f}, "
      f"il più basso {min(solo_costante):.2f}")
print(f"ADF con costante e trend:  p medio {np.mean(con_trend):.0e}, "
      f"il più alto {max(con_trend):.0e}")
```

```text
ADF con la sola costante:  p medio 0.96, il più basso 0.88
ADF con costante e trend:  p medio 2e-10, il più alto 3e-09
```

Con la sola costante l'ADF non rifiuta mai, e chi applica la regola alla lettera
differenzia, cioè sovradifferenzia. Inserendo il trend nella specificazione, le
stesse serie danno il verdetto opposto, con un $p$ praticamente nullo. Lo stesso
accade con il KPSS, che a seconda della specificazione ha come ipotesi nulla la
stazionarietà attorno a una costante oppure attorno a un trend: per entrambi i
test occorre sapere quale delle due domande si è posta. I due verdetti opposti
non indicano un difetto dei test, che stanno semplicemente rispondendo a domande
diverse.

**2. Scegliere gli ordini con un criterio di informazione.** Si stimano tutte le
combinazioni di $(p,q)$ entro una griglia e si sceglie quella che minimizza
l’AIC, il criterio di informazione proposto da Akaike nel 1974
{cite}`akaike1974new`:

$$
\mathrm{AIC} = 2k - 2\ln \hat{L},
$$

dove $\hat{L}$ è la verosimiglianza massimizzata e $k$ il numero di parametri.
Il primo termine penalizza la complessità, il secondo premia l'aderenza ai dati:
è lo stesso compromesso bias-varianza del
{doc}`capitolo sul Machine Learning </MachineLearning/overview>`, misurato con
la verosimiglianza invece che con l'errore su un insieme di validazione. Il BIC
di Schwarz {cite}`schwarz1978estimating` ($k\ln n - 2\ln\hat L$, con $n$ il
numero di osservazioni) penalizza i parametri tanto più quante più osservazioni
ci sono, e tende quindi a scegliere modelli più piccoli.

Due dettagli cambiano il valore dell'AIC. Il primo è che in $k$ entra anche la
varianza dell'innovazione, oltre ai $\phi$, ai $\theta$ e alla costante.
`statsmodels` la conta (per un ARMA(1,1) con costante $k=4$), e chi rifà il
calcolo a mano con $k=3$ sbaglia di due unità, che sono la soglia sotto la quale
l'AIC non distingue fra i modelli. Il secondo è che il termine $2k$ è una
correzione asintotica, che su campioni corti va sostituita con la versione
corretta per il campione finito, l’AICc
$= \mathrm{AIC} + \frac{2k(k+1)}{n-k-1}$. La versione corretta è esatta per la
regressione lineare gaussiana e approssimata per gli ARIMA, per i quali la
raccomanda il manuale di Hyndman e Athanasopoulos, e le loro librerie la usano
per impostazione predefinita {cite}`hyndman2021forecasting`. Con seicento
osservazioni e quei quattro parametri la differenza fra AIC e AICc è di sette
centesimi. Con quaranta osservazioni e sei parametri supera le due unità e,
poiché pesa di più sui modelli più grandi (rispetto a un modello con due
parametri la correzione è più alta di 2,2), può cambiare la scelta.

Si noti che l'AIC è una quantità relativa: il suo valore assoluto non ha
significato, e contano soltanto le differenze
$\Delta_i = \mathrm{AIC}_i - \mathrm{AIC}_{\min}$. La soglia convenzionale delle
due unità ha una lettura precisa, perché $e^{-\Delta_i/2}$ è la verosimiglianza
relativa del modello $i$ rispetto al migliore. A $\Delta = 2$ vale $0{,}37$, e
il modello resta del tutto plausibile; a $\Delta = 10$ vale $0{,}007$, e il
modello non è più plausibile {cite}`burnham2004multimodel`. Differenze inferiori
alle due unità non bastano quindi a preferire un modello all'altro.

Le differenze, inoltre, hanno senso solo fra modelli stimati sugli stessi dati,
ed è per questo che $d$ si fissa al passo 1 e non entra nella griglia.
Differenziare cambia i dati su cui si calcola la verosimiglianza (una serie
differenziata una volta ha un'osservazione in meno), e due AIC calcolati su
dati diversi non si possono sottrarre. Lo stesso vale per le trasformazioni.
L'AIC di un modello su $\log x_t$ e quello di un modello su $x_t$ non sono
sulla stessa scala, e la differenza fra i due è dominata dal cambio di
variabile, non dal modello.

Su una serie positiva il confronto diretto è dominato dal termine jacobiano
$2\sum_t \log x_t$, che nasce dal cambio di variabile e va incluso nel
confronto prima di sottrarre i due AIC. Per duecento punti che crescono in
proporzione costante da un centinaio a circa settecento, il termine vale circa
$2\,230$. Il calcolo è semplice, perché con una crescita in proporzione
costante la media dei logaritmi è quella dei due estremi, e il termine vale
quindi $2 \cdot 200 \cdot \tfrac12(\log 100 + \log 700)$. Il valore è più di
mille volte la soglia delle due unità, e dipende soltanto da quanti sono e da
quanto sono grandi i valori della serie, non dal loro ordine. Tolto quel
termine, il vantaggio del logaritmo, se esiste, ha la grandezza di una normale
differenza fra modelli: il confronto diretto misurava soprattutto l'unità di
misura.

**3. Verificare i residui.** [Se il modello ha colto la struttura della serie,
i residui $\hat\varepsilon_t = x_t - \hat x_t$ devono essere rumore
bianco]{.pt-matita}, cioè avere media nulla, varianza costante e nessuna
autocorrelazione. Si usano di solito due strumenti, che rispondono a due
domande diverse.

Il Q-Q plot riguarda la forma della distribuzione, e non dice se i residui
siano rumore bianco. Confronta i quantili empirici dei residui con quelli di
una distribuzione normale: se i punti stanno su una retta, la distribuzione dei
residui è vicina a una normale, come si assume quando si scrive la
verosimiglianza gaussiana. Il grafico è rapido da produrre, ma resta un
giudizio a occhio.

Il test di Ljung-Box riguarda invece la memoria rimasta, e verifica
congiuntamente le prime $\ell$ autocorrelazioni dei residui:

$$
Q = n(n+2) \sum_{k=1}^{\ell} \frac{\hat\rho_k^2}{n-k},
$$

dove $n$ è il numero di osservazioni, $\ell$ il numero di ritardi esaminati e
$\hat\rho_k$ l'autocorrelazione campionaria al ritardo $k$. La lettera dei
ritardi segue la notazione di Hyndman e Athanasopoulos, e non va confusa con il
livello $\ell_t$ del lisciamento esponenziale, che porta un pedice. Sotto
l'ipotesi nulla di assenza di autocorrelazione, $Q$ si distribuisce
*asintoticamente* come una $\chi^2$. Si tratta di un'approssimazione valida per
$n$ grande, che regge se i ritardi esaminati sono pochi rispetto alle
osservazioni. La regola d'uso fissa $\ell = 10$ per una serie senza stagionalità
e $\ell = 2m$ per una serie stagionale, ma non oltre $n/5$ e sempre più di
$p+q$, altrimenti i gradi di libertà del test diventano nulli o negativi
{cite}`hyndman2021forecasting`.

Il numero di gradi di libertà, però, cambia il risultato. Applicato ai residui
di un ARMA stimato, il test va calcolato con $\ell - (p+q)$ gradi di libertà e
non con $\ell$ {cite}`hyndman2021forecasting`. La ragione è che i coefficienti
AR e MA sono stati adattati agli stessi dati, e quell'adattamento toglie ai
residui una parte dell'autocorrelazione: ogni coefficiente stimato consuma un
grado di libertà (la costante no), e di quella riduzione bisogna tenere conto.
Omettere la correzione è la scorciatoia più diffusa in questa materia (le
librerie la consentono, perché il parametro va passato esplicitamente), e
produce sempre un risultato ottimistico: aumenta il $p$-value, cioè fa sembrare
i modelli più adeguati di quanto siano. Sull'ARMA scelto con seicento
osservazioni le due letture danno $0{,}71$ senza correzione e $0{,}51$ con la
correzione.

Anche il verso del test richiede attenzione, perché è controintuitivo: qui si
spera di non rifiutare l'ipotesi nulla. Un $p$-value alto significa «non c'è
evidenza di struttura residua», e il modello si può tenere; un $p$-value basso
significa che una parte della struttura è rimasta fuori dal modello. È il verso
opposto a quello dell'ADF del passo 1.

Non rifiutare l'ipotesi nulla non dimostra che i residui siano rumore bianco:
indica soltanto che il test, con quei dati, non ha trovato prove del contrario.
È la stessa asimmetria di ogni test d'ipotesi, ed è la ragione per cui la
diagnostica non sostituisce la validazione su dati futuri, trattata nella
{doc}`sezione su validazione e feature </SerieTemporali/validazione-e-feature>`.

`````

Il ciclo si riassume così: si stima, si seleziona, si verifica, e se negli
errori si vede ancora una regolarità si torna indietro. È la stessa disciplina
che nel Machine Learning tiene separati i dati su cui il modello impara da
quelli su cui lo si valuta, applicata qui a un oggetto diverso.

Il criterio che sceglie fra i modelli si chiama AIC, e un valore più basso
indica un modello migliore. L'AIC ha significato solo nelle differenze fra
modelli, e la differenza va letta con una soglia: fra due modelli che distano
meno di due unità l'AIC non indica una preferenza difendibile. La soglia di due
unità è una convenzione della disciplina, non una legge di natura, ma ha un
significato preciso: a due unità di distanza il modello peggiore conserva più
di un terzo della plausibilità del migliore {cite}`burnham2004multimodel`.

Il test che esamina gli errori si chiama **Ljung-Box**, dal nome dei due
statistici che lo misero a punto nel 1978 {cite}`ljung1978measure`, e risponde a
una sola domanda: negli errori del modello si vede ancora una regolarità, o
sembrano dovuti al caso? Una successione di numeri priva di qualunque regolarità
si chiama **rumore bianco**, e per gli errori di un modello è il risultato
migliore possibile, perché indica che il modello ha estratto dalla serie tutta
la regolarità che conteneva.

La risposta del test è un numero fra $0$ e $1$, il $p$-value introdotto nella
{doc}`sezione su probabilità e
statistica </Matematica/probabilita-statistica>`: la probabilità che errori
privi di qualunque regolarità ne mostrino per puro caso una marcata almeno
quanto quella osservata. Il valore va letto al contrario di quanto verrebbe
naturale. Un valore alto indica che negli errori non c'è evidenza di
regolarità, e il modello va bene finché non se ne trova uno migliore; un valore
vicino a zero indica che una regolarità c'è, e che il modello l'ha lasciata
fuori. Per convenzione la soglia usata è $0{,}05$.

### In pratica: l'AIC sceglie, Ljung-Box giudica

L'intera procedura si può osservare su una serie di cui conosciamo la risposta,
perché la generiamo noi da un ARMA(2,1). Si tratta di un ARIMA senza la
differenziazione (la I centrale): la serie generata è già stazionaria, e non
c'è niente da differenziare. Il modello usa due valori passati e una scossa
passata.

```python
import warnings
import numpy as np
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Gli avvisi sui valori di partenza qui non interessano; quelli di mancata
# convergenza sì, perché l'AIC di una stima non convergita non è affidabile.
warnings.simplefilter("ignore")

# Una serie generata da un ARMA(2,1) NOTO: la risposta giusta la sappiamo.
processo = ArmaProcess(ar=np.r_[1, -0.6, -0.25], ma=np.r_[1, 0.4])

def scegli(serie):
    """Stima tutte le combinazioni fino a ordine 3 e le ordina per AIC;
    restituisce anche quelle la cui stima non è arrivata a convergenza."""
    esiti, non_convergenti = [], []
    for p in range(4):
        for q in range(4):
            # d è fissato al passo 1 e NON entra nella griglia: differenziare
            # cambia i dati, e due AIC su dati diversi non si sottraggono
            with warnings.catch_warnings(record=True) as avvisi:
                warnings.simplefilter("always", ConvergenceWarning)
                aic = ARIMA(serie, order=(p, 0, q)).fit().aic
            if any(issubclass(a.category, ConvergenceWarning) for a in avvisi):
                non_convergenti.append(f"ARMA({p},{q})")
            esiti.append((aic, p, q))
    return sorted(esiti), non_convergenti

def ljung_box(residui, p, q, lags=10):
    """p-value di Ljung-Box sui residui di un ARMA(p,q) stimato.
    I gradi di libertà sono lags - (p+q): i parametri già spesi per
    adattare il modello non contano come prove d'innocenza."""
    esito = acorr_ljungbox(residui, lags=[lags], model_df=p + q, return_df=True)
    return esito["lb_pvalue"].iloc[0]

for n in (600, 2000):
    rng = np.random.default_rng(0)
    serie = processo.generate_sample(nsample=n, distrvs=rng.standard_normal)
    classifica, non_convergenti = scegli(serie)
    posto = [i for i, (_, p, q) in enumerate(classifica) if (p, q) == (2, 1)][0]
    print(f"\ncon {n} osservazioni (il vero modello è ARMA(2,1)):")
    for i, (aic, p, q) in enumerate(classifica[:3]):
        print(f"   ARMA({p},{q})   AIC = {aic:8.1f}   (+{aic - classifica[0][0]:.1f})")
    aic, p, q = classifica[posto]
    print(f"   il VERO ARMA(2,1) è {posto + 1}° a +{aic - classifica[0][0]:.1f}")
    print(f"   stime non arrivate a convergenza: "
          f"{', '.join(non_convergenti) or 'nessuna'}")

    p, q = classifica[0][1], classifica[0][2]
    residui = ARIMA(serie, order=(p, 0, q)).fit().resid
    pv = ljung_box(residui, p, q)
    voto = "nessuna evidenza di struttura" if pv > 0.05 else "resta struttura"
    print(f"   Ljung-Box sul modello scelto: p = {pv:.3f}  ->  {voto}")
    print(f"   (senza togliere i {p + q} gradi già spesi: p = "
          f"{ljung_box(residui, 0, 0):.3f})")

# e su un modello deliberatamente troppo povero? (nessun parametro: model_df=0)
pv = ljung_box(ARIMA(serie, order=(0, 0, 0)).fit().resid, 0, 0)
print(f"\nLjung-Box su un modello vuoto (0,0,0): p = {pv:.1e}  ->  resta struttura")
```

```text

con 600 osservazioni (il vero modello è ARMA(2,1)):
   ARMA(1,1)   AIC =   1707.9   (+0.0)
   ARMA(2,0)   AIC =   1708.3   (+0.4)
   ARMA(3,0)   AIC =   1709.4   (+1.5)
   il VERO ARMA(2,1) è 5° a +1.8
   stime non arrivate a convergenza: ARMA(3,3)
   Ljung-Box sul modello scelto: p = 0.514  ->  nessuna evidenza di struttura
   (senza togliere i 2 gradi già spesi: p = 0.706)

con 2000 osservazioni (il vero modello è ARMA(2,1)):
   ARMA(2,1)   AIC =   5687.9   (+0.0)
   ARMA(1,2)   AIC =   5688.4   (+0.6)
   ARMA(3,2)   AIC =   5688.8   (+1.0)
   il VERO ARMA(2,1) è 1° a +0.0
   stime non arrivate a convergenza: nessuna
   Ljung-Box sul modello scelto: p = 0.407  ->  nessuna evidenza di struttura
   (senza togliere i 3 gradi già spesi: p = 0.705)

Ljung-Box su un modello vuoto (0,0,0): p = 0.0e+00  ->  resta struttura
```

Con 600 osservazioni l'AIC sbaglia: sceglie un ARMA(1,1) invece del vero
ARMA(2,1). I margini, però, sono piccoli. Il secondo classificato dista $+0{,}4$
dal primo, il terzo $+1{,}5$, e il vero ARMA(2,1) arriva quinto a $+1{,}8$:
tutti questi modelli stanno entro le due unità sotto le quali l'AIC non indica
una preferenza. L'AIC non ha quindi scartato il modello vero, ma lo ha messo fra
i modelli che non sa distinguere dagli altri, ed è la conclusione corretta con
seicento osservazioni.

Delle sedici stime, una non è giunta a convergenza, quella dell'ARMA(3,3). Il
suo AIC non è affidabile, e in questo caso non cambia il risultato solo perché
il modello si trova lontano dalla testa della classifica.

Il test di Ljung-Box sul modello scelto dà $p = 0{,}514$: su questi dati il test
non trova evidenza di struttura residua. Non trovare evidenza non equivale a
dimostrare che la struttura manchi, ma è il massimo che una diagnostica possa
offrire. Senza togliere i gradi di libertà già
usati per stimare il modello, il $p$ sale a $0{,}706$: è la lettura ottimistica
che le librerie consentono, e che fa sembrare il modello più adeguato di quanto
sia. Il modello «sbagliato» è comunque del tutto accettabile, perché sulle serie
reali il modello vero non esiste, e l'obiettivo è trovarne uno che non lasci
fuori alcuna struttura.

Con 2000 osservazioni l'AIC trova l'ordine giusto, anche se il secondo
classificato è ancora vicino, a $+0{,}6$. Si potrebbe concludere che basti avere
più dati, ma sarebbe una conclusione affrettata, perché si basa su un solo
esperimento riuscito. Lo stesso esperimento si ripete allora venti volte,
cambiando ogni volta soltanto il seme, cioè il numero da cui parte il generatore
di numeri casuali e che determina quale serie, fra le infinite che quel modello
può produrre, viene generata.

```{code-block} python
:class: pt-lento

# pt-lento: 640 stime ARIMA, parecchi minuti su CPU
for n in (600, 2000):
    esatti, p_minimo = 0, 1.0
    for seme in range(20):
        rng = np.random.default_rng(seme)
        serie = processo.generate_sample(nsample=n, distrvs=rng.standard_normal)
        classifica, _ = scegli(serie)
        p, q = classifica[0][1], classifica[0][2]
        esatti += (p, q) == (2, 1)
        residui = ARIMA(serie, order=(p, 0, q)).fit().resid
        p_minimo = min(p_minimo, ljung_box(residui, p, q))
    print(f"n = {n}: ordine esatto in {esatti} serie su 20, "
          f"p di Ljung-Box mai sotto {p_minimo:.3f}")
```

```text
n = 600: ordine esatto in 1 serie su 20, p di Ljung-Box mai sotto 0.127
n = 2000: ordine esatto in 5 serie su 20, p di Ljung-Box mai sotto 0.175
```

Più dati aiutano, e il risultato lo mostra: l'ordine giusto viene scelto una
volta su venti con seicento osservazioni e cinque volte su venti con duemila. I
dati in più non bastano però, perché anche con duemila osservazioni l'AIC manca
il modello vero tre volte su quattro.

[L'AIC serve a scegliere il modello che prevede meglio, non a ritrovare quello
che ha generato i dati]{.pt-matita}, e quando due modelli spiegano i dati quasi
ugualmente bene i due obiettivi non coincidono. Se l'obiettivo è identificare il
modello vero, è più adatto il BIC, un criterio affine che penalizza i parametri
tanto più severamente quante più osservazioni ci sono.

Con tutti i semi e con entrambe le numerosità vale invece un'altra conclusione:
il test di Ljung-Box sul modello scelto non rifiuta mai, e il $p$-value più
basso nei quaranta esperimenti è $0{,}13$. Questo non prova che i modelli siano
giusti. Con un test ben tarato e prove indipendenti, un minimo così alto si
verificherebbe meno di una volta su duecento: è il segno che scegliere il
modello sugli stessi dati rende il test conservativo.

Sul modello vuoto, infine, il $p$-value scende a zero. Il modello «vuoto»,
l'ARMA($0,0$), non usa né valori passati né scosse passate, e afferma soltanto
che la serie oscilla a caso attorno alla propria media. Su una serie che ha una
memoria, negli errori di questo modello resta tutta la memoria della serie, e il
test la rileva senza difficoltà.

Resta un'ultima avvertenza, che la
{doc}`sezione su validazione e feature </SerieTemporali/validazione-e-feature>`
riprende quando costruisce il backtesting: anche la scelta di $p$ e $q$ usa i
dati. Nell'esperimento le sedici combinazioni sono state provate su tutta la
serie, dal primo all'ultimo giorno. Se ora misurassimo l'errore del modello
scelto su quegli stessi giorni, otterremmo un valore migliore di quello reale,
perché il modello è stato scelto conoscendo anche i giorni che avrebbero dovuto
servire a valutarlo.

Con l'AIC il danno è limitato, perché la penalità serve proprio a togliere, in
media, il vantaggio che ogni modello ha sui giorni su cui è stato stimato; e
l'AIC si usa per confrontare i modelli fra loro, non per dire di quanto
sbaglierà quello scelto. Il problema diventa grave quando la scelta si basa
sull'errore misurato su un tratto di serie tenuto da parte, cioè nel
backtesting: in quel caso la scelta del modello va fatta all'interno di quel
procedimento, e non prima.

## Il mondo entra nella serie: SARIMAX e VAR

Finora la serie è stata spiegata soltanto con il proprio passato. Il gelataio,
però, sa che le sue vendite dipendono dal tempo atmosferico, e il negoziante sa
che le sue dipendono dalle promozioni. Come si inseriscono queste informazioni
nel modello?

`````{tab} Elementare

Le strade sono due, e corrispondono a due situazioni diverse.

Nella prima situazione hai una serie da prevedere e altre informazioni che la
influenzano ma che non ti interessa prevedere, come la temperatura, i giorni
festivi o il prezzo di listino. Queste informazioni si chiamano variabili
**esogene**, cioè «che vengono dall'esterno», e si aggiungono al modello come
contributi che si sommano a ciò che la serie spiega già con il proprio passato.
La sigla del modello diventa SARIMAX, dove la X finale indica le variabili
esterne.

Questa strada nasconde un problema che si scopre sempre troppo tardi. Per
prevedere le vendite di domani usando il tempo atmosferico serve il tempo di
domani, che non è ancora noto. Una variabile esterna, quindi, o è nota in
anticipo per costruzione (il calendario, i giorni di chiusura, una promozione
già decisa), oppure va prevista a sua volta, e in quel caso nella previsione
finale entrano due errori invece di uno. Le variabili esogene davvero utili sono
quasi sempre del primo tipo.

Nella seconda situazione hai più serie che si influenzano a vicenda e vuoi
prevederle tutte insieme, come il reddito e i consumi, o la domanda e il prezzo.
In questo caso nessuna serie è più importante delle altre: ognuna dipende dal
proprio passato e da quello delle altre. È il modello VAR, dove la V sta per
«vettoriale»: invece di un numero alla volta, il modello tratta a ogni istante
una fila di numeri, uno per ciascuna serie.

Il VAR conviene a una condizione: che le serie si aiutino davvero a prevedersi
l'una con l'altra. Se non lo fanno, il modello resta lecito, e continua a
indicare quanto le serie possono sbagliare *insieme*, ma non dà previsioni
migliori; e i suoi parametri, il cui numero cresce con il quadrato del numero di
serie, vanno stimati comunque.

Per verificarlo esiste un test, proposto nel 1969 dall'economista Clive
Granger, da cui prende il nome {cite}`granger1969investigating`. Il difetto
maggiore del test è il nome: si parla di «causalità di Granger», ma il test non
dice affatto che una serie provoca l'altra. [Dice soltanto che il passato di
una serie aiuta a prevedere l'altra]{.pt-matita}. Se le vendite di gelato e
quelle di condizionatori salgono insieme d'estate, il passato di ciascuna delle
due serie può aiutare a «prevedere» l'altra, ma a farle salire entrambe è il
caldo, che non è né l'una né l'altra. Il test fa un'affermazione sui dati, non
sul mondo, e chi la usa come prova di un rapporto di causa commette un errore
che ha prodotto mezzo secolo di equivoci.

`````

`````{tab} Superiore

Il modello **SARIMAX** aggiunge al SARIMA una componente di regressione su $r$
variabili esogene $\mathbf{z}_t$:

$$
x_t = \boldsymbol{\beta}^\top \mathbf{z}_t + \eta_t ,
$$

dove $\eta_t$ segue un SARIMA($p,d,q$)($P,D,Q$)$_m$. Il modello è quindi una
regressione il cui errore non è indipendente, ma ha una struttura temporale. È
anche il motivo per cui una regressione lineare ordinaria stimata su dati
temporali produce errori standard sbagliati per i coefficienti, di solito troppo
piccoli, e test troppo ottimisti.

Il modello ha un vincolo operativo: una previsione a orizzonte $h$ richiede i
valori $\mathbf{z}_{T+1},\dots,\mathbf{z}_{T+h}$. Questi valori o sono noti per
costruzione (calendario, festività, promozioni pianificate), o vanno previsti, e
in quel caso la loro incertezza si propaga alla previsione finale senza che gli
intervalli standard ne tengano conto.

Il modello **VAR($p$)** tratta invece $N$ serie come un vettore
$\mathbf{x}_t \in \mathbb{R}^N$. Nel capitolo $N$ indica sempre il numero di
serie osservate insieme, mentre $n$ resta il numero di osservazioni di una
serie, e la lettera $d$ è già riservata all'ordine di differenziazione. Il
modello si scrive

$$
\mathbf{x}_t = \mathbf{c} + \mathbf{A}_1 \mathbf{x}_{t-1} + \dots +
\mathbf{A}_p \mathbf{x}_{t-p} + \boldsymbol{\varepsilon}_t ,
$$

dove le $\mathbf{A}_i$ sono matrici $N \times N$. La condizione di
stazionarietà è l'analogo multivariato di quella dell'AR: le radici di
$\det(\mathbf{I} - \mathbf{A}_1 z - \dots - \mathbf{A}_p z^p)$ devono stare
fuori dal cerchio unitario. Il numero di parametri cresce come $pN^2$, a cui si
aggiungono le $N$ intercette e gli $N(N+1)/2$ elementi distinti della
covarianza delle innovazioni; per questo il VAR è praticabile su poche serie e
diventa rapidamente ingestibile su molte.

Il **test di causalità di Granger** verifica se i ritardi di una serie
migliorano significativamente la previsione di un'altra rispetto ai soli
ritardi di quest'ultima. È un test $F$ fra due regressioni annidate, con
l'ipotesi nulla che i coefficienti aggiuntivi siano tutti nulli, e richiede
serie stazionarie. Il verso è quello dell'ADF del passo 1, non quello del KPSS:
si spera di rifiutare, perché un rifiuto indica che i ritardi dell'altra serie
servono. Un $p$-value basso dice quindi «Granger-causa», mentre un $p$ alto
dice che non ci sono prove che i ritardi incrociati migliorino la previsione.
Poiché il test è asimmetrico, va eseguito in entrambe le direzioni. Il verdetto
dipende inoltre dalle altre variabili presenti nella regressione, perché una
causalità di Granger fra due serie può scomparire appena se ne aggiunge una
terza, come accade spesso con i dati reali; e dipende anche dal numero di
ritardi scelto.

Il test di Granger, però, *non* è un test di validità del VAR. Un VAR le cui
matrici $\mathbf{A}_i$ risultano diagonali è un modello perfettamente
specificato, che si riduce a tanti AR univariati (a tanti VAR più piccoli, se
le matrici sono diagonali a blocchi). Rispetto alla stima separata di quegli
AR, il VAR continua ad aggiungere qualcosa ogni volta che le innovazioni
$\boldsymbol{\varepsilon}_t$ sono correlate nello stesso istante, sia per gli
intervalli congiunti sia per le funzioni di risposta all'impulso. Il test di
Granger è un test di esclusione su un blocco di coefficienti: risponde alla
domanda «i ritardi incrociati servono?», non alla domanda «il VAR è lecito?».

Il nome trae in inganno, perché [la causalità di Granger non è
causalità]{.pt-matita}: è **precedenza predittiva**, e soltanto questo. Due
serie guidate da una terza causa comune non osservata si «Granger-causano» a
vicenda, mentre una causa vera che agisce più in fretta del passo di
campionamento non viene rilevata affatto. Il test afferma che «il passato di $A$
aiuta a prevedere $B$», cioè fa un'affermazione sui dati e non sul mondo. La
scala della causalità di Judea Pearl, presentata nella
{doc}`sezione su probabilità e statistica </Matematica/probabilita-statistica>`,
serve a tenere distinte queste due cose: un test di Granger si colloca sul primo
gradino, quello delle associazioni fra dati osservati.

`````

## Lisciamento esponenziale: da SES a Holt-Winters

La famiglia ARIMA descrive esplicitamente la memoria della serie: un certo
numero di valori passati, un certo numero di scosse passate, e un coefficiente
per ciascuno. Esiste una seconda famiglia, altrettanto classica, che non
specifica nulla di tutto questo e ottiene lo stesso effetto con molti meno
parametri: il **lisciamento esponenziale** (*exponential smoothing*). Al posto
dei coefficienti usa una media, calcolata su tutto il passato in una volta sola.

`````{tab} Elementare

Per prevedere le vendite di domani potresti calcolare la media di tutti i giorni
passati. Ma il mese scorso conta davvero quanto ieri? No, e per questo il
lisciamento esponenziale calcola una media *pesata*, in cui ieri pesa molto,
l'altro ieri un po’ meno, la settimana scorsa ancora meno, e così via. [A ogni
passo indietro il peso si riduce della stessa frazione, come un ricordo che
sbiadisce sempre allo stesso ritmo]{.pt-matita}: nitido per ieri, sfocato per la
settimana scorsa, quasi assente per un anno fa.

Non serve conservare il registro di tutti i giorni passati: basta un solo
numero, la stima di ieri, che ogni sera si sposta un poco verso il valore
appena osservato. Di quanto si sposti lo decide una manopola. Se la manopola è
girata tutta da un lato, il metodo insegue ogni oscillazione e dimentica in
fretta; più la si gira dall'altro, più lentamente il metodo cambia stima, fino
a non cambiarla affatto. Con la manopola a 30 su 100, il giorno di oggi riceve
un peso di 30, ieri il settanta per cento di quel peso, cioè 21, l'altro ieri
quasi 15, e così via: ogni aggiornamento, infatti, conserva il settanta per
cento della stima precedente.

La versione di base tiene conto soltanto del livello, cioè di dove si trova la
serie in questo momento. Se la serie sale con regolarità, serve anche una stima
di *quanto* sale, e si aggiunge il trend. Se la serie ha un'oscillazione
stagionale, si aggiunge anche quella. I gradini sono quindi tre: il livello,
poi livello e trend, poi livello, trend e stagionalità. Con tutte e tre le
componenti il metodo si chiama Holt-Winters, dal nome di due studiosi: Charles
Holt lo propose nel 1957, con la tendenza e con la stagione, e Peter Winters
nel 1960 lo mise alla prova su serie reali. Se la tendenza va prolungata molto
in avanti, la si smorza, perché nessuna crescita dura per sempre, e una salita
che si attenua gradualmente sbaglia meno di una che prosegue invariata per
anni.

`````

`````{tab} Superiore

Il lisciamento esponenziale semplice (SES) stima soltanto il livello $\ell_t$, e
a ogni passo lo aggiorna come media pesata fra la nuova osservazione e la stima
precedente:

$$
\ell_t = \alpha\, x_t + (1-\alpha)\,\ell_{t-1},
\qquad
\hat{x}_{t+1} = \ell_t,
$$

dove $\alpha \in (0,1)$ è il fattore di lisciamento. Sviluppando la ricorsione
fino all'inizio della serie si ottiene
$\ell_t = \alpha \sum_{j=0}^{t-1} (1-\alpha)^j x_{t-j} + (1-\alpha)^t \ell_0$. I
pesi $\alpha(1-\alpha)^j$ decadono esponenzialmente e, per $t$ grande, quando il
peso residuo dell'inizializzazione $\ell_0$ è ormai trascurabile, la loro somma
tende a $1$. Con $\alpha = 0{,}3$ i pesi valgono
$0{,}30,\ 0{,}21,\ 0{,}147,\ \dots$

Il metodo di **Holt** aggiunge una componente di trend $b_t$:

$$
\ell_t = \alpha\, x_t + (1-\alpha)(\ell_{t-1} + b_{t-1}),
\qquad
b_t = \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\,b_{t-1},
$$

e la previsione a $h$ passi è $\hat{x}_{t+h} = \ell_t + h\,b_t$. Il metodo di
**Holt-Winters** aggiunge infine la stagionalità $s_t$ di periodo $m$, qui in
forma additiva:

$$
\begin{aligned}
\ell_t &= \alpha\,(x_t - s_{t-m}) + (1-\alpha)(\ell_{t-1}+b_{t-1}), \\
b_t &= \beta\,(\ell_t - \ell_{t-1}) + (1-\beta)\,b_{t-1}, \\
s_t &= \gamma\,(x_t - \ell_{t-1} - b_{t-1}) + (1-\gamma)\,s_{t-m},
\end{aligned}
\qquad
\hat{x}_{t+h} = \ell_t + h\,b_t + s_{t+h-m(k+1)},
$$

dove $k = \lfloor (h-1)/m \rfloor$. L'indice stagionale riusa sempre l'ultimo
ciclo stimato, quindi anche oltre un periodo intero ($h > m$) la previsione non
fa mai riferimento a stagioni non ancora osservate. I tre fattori
$\alpha,\beta,\gamma$ sono compresi fra $0$ e $1$, con il vincolo aggiuntivo
$\gamma \le 1-\alpha$ imposto da questa parametrizzazione, e regolano la
velocità con cui livello, trend e stagionalità si adeguano ai nuovi dati. Qui
$\gamma$ è un fattore di lisciamento e non l'autocovarianza $\gamma(k)$
dell'ACF: è la notazione consolidata di questa famiglia di metodi, e le due
grandezze non hanno alcun rapporto. Le equazioni seguono la forma a componenti
di Hyndman e Athanasopoulos, in cui questo $\beta$ si scrive $\beta^*$. Nella
loro forma a correzione d'errore la pendenza si aggiorna con $\alpha\beta^*$, e
chi confronta i valori stimati da due librerie deve sapere quale delle due forme
sta leggendo.

Questi metodi hanno una formulazione moderna nei modelli **ETS** (*Error, Trend,
Seasonal*) in forma spazio-stato, che aggiungono un'interpretazione
probabilistica e gli intervalli di previsione. Le tre componenti si combinano
fra loro: l'errore può essere additivo o moltiplicativo, il trend assente,
additivo o additivo smorzato, la stagionalità assente, additiva o
moltiplicativa. Fra le combinazioni si sceglie con l'AICc
{cite}`hyndman2021forecasting`. Il trend smorzato si introduce perché un trend
lineare prolungato su orizzonti lunghi tende a sovrastimare. Con un fattore di
smorzamento $0<\kappa<1$ (in letteratura si indica con $\phi$, che qui è già il
coefficiente dell'AR) la previsione diventa
$\hat{x}_{t+h} = \ell_t + (\kappa + \kappa^2 + \dots + \kappa^h)\,b_t$. In
questo modo la pendenza si attenua, e la previsione converge a
$\ell_t + b_t\,\kappa/(1-\kappa)$ {cite}`gardner1985forecasting`.

[Il lisciamento esponenziale semplice, infine, coincide con un particolare
ARIMA]{.pt-matita}. Scrivendo l'aggiornamento come
$\ell_t = \ell_{t-1} + \alpha e_t$, dove $e_t = x_t - \ell_{t-1}$ è l'errore a
un passo, si ricava $x_t - x_{t-1} = e_t - (1-\alpha)\,e_{t-1}$: una media
mobile di ordine uno sulla serie differenziata, cioè un ARIMA(0,1,1) con
$\theta = \alpha - 1$ {cite}`hyndman2021forecasting`. Per $\alpha \to 1$ il
$\theta$ tende a zero e resta la passeggiata aleatoria; per $\alpha \to 0$ tende
a $-1$, che è il segno della sovradifferenziazione. Un lisciamento quasi
immobile indica quindi che la serie è rumore attorno a un livello fisso, e che
differenziarla era superfluo.

`````

## Lo stato che non si vede: il filtro di Kalman

Nel lisciamento esponenziale il parametro $\alpha$ è stato finora una scelta
soggettiva: con un valore grande la stima insegue ogni oscillazione, con un
valore piccolo reagisce in ritardo. Il filtro di Kalman lo ricava invece da due
incertezze dichiarate: quanto varia la grandezza che si vuole conoscere, e
quanto sbaglia lo strumento che la misura. Il filtro viene dall'ingegneria dei
sistemi di controllo, e si basa sul modello a spazio di stato della
{doc}`sezione sui sistemi dinamici
</StateSpaceModel/dai-sistemi-dinamici-a-s4>`: lo stato, cioè un piccolo insieme
di variabili che non si osservano, evolve nel tempo, e la misura ne fornisce
un'immagine affetta da rumore.

Rudolf Kálmán pubblicò nel 1960 il metodo per aggiornare la stima dello stato a
ogni nuova misura {cite}`kalman1960new`. Il ciclo su cui il metodo si basa
(prevedere lo stato, osservare la misura, correggere) era però già noto: lo
avevano descritto l'astronomo danese Thorvald Thiele nel 1880 e, alla fine degli
anni Cinquanta, Ruslan Stratonovich e Peter Swerling
{cite}`russell2020artificial`. Il nome è rimasto a Kálmán perché l'ingegneria ha
adottato la sua versione. Il lisciamento esponenziale è un caso particolare del
filtro.

`````{tab} Elementare

Il magazzino di un ricambista contiene ottomila articoli, e per ciascuno due
numeri indicano quanti pezzi sono disponibili. Il primo lo fornisce il
gestionale, cioè il programma che registra i movimenti: ieri i pezzi erano
quaranta, oggi ne sono usciti sei ed è arrivato un bancale da dieci, quindi oggi
sono quarantaquattro. Il secondo lo fornisce il magazziniere, che ogni tanto va
allo scaffale e conta i pezzi: oggi il conteggio dà quarantuno. Il numero di
pezzi effettivamente presenti, che nessuno dei due numeri conosce con certezza,
è lo stato.

Nessuno dei due numeri è esatto. Il gestionale non registra le rotture, i resi
riposti nel posto sbagliato, il pezzo preso di fretta senza annotarlo; e questi
errori si accumulano, perché ogni giorno senza controlli se ne aggiunge uno
nuovo. Il magazziniere, dal canto suo, conta in fretta su scaffali alti e
sbaglia di uno o due pezzi, ma il suo errore riguarda soltanto il conteggio di
oggi e non si somma a quello di ieri.

Che cosa scrivere, allora, sulla scheda dell'articolo? Prendere il conteggio e
ignorare il gestionale vuol dire sprecare ciò che si sapeva; tenere il
gestionale e ignorare il conteggio è ostinazione. La stima giusta sta in mezzo,
e la sua posizione dipende dal confronto fra i due margini di errore. Se il
magazziniere è preciso e il gestionale non viene riallineato da tre settimane,
la stima si sposta quasi del tutto verso il conteggio; se il conteggio è stato
fatto di corsa e il gestionale è stato riallineato ieri, si sposta appena.

La proporzione dello spostamento ha un nome preso dall'ingegneria, **guadagno**,
e si ricava dai due margini. Si eleva al quadrato ciascun margine, perché due
errori indipendenti si combinano sommando i quadrati, come i cateti di un
triangolo rettangolo, e si guarda quale frazione del totale spetta al quadrato
del gestionale. Con un margine di tre pezzi per il gestionale e di uno per il
conteggio, i quadrati sono nove e uno, il totale è dieci e il guadagno è nove
decimi. La sorpresa, cioè i quarantuno pezzi contati meno i quarantaquattro
previsti, vale meno tre, e nove decimi di meno tre fanno meno due virgola sette:
sulla scheda si scrive quindi quarantuno virgola tre. Un numero con la virgola
non può essere un conteggio di pezzi, ma è una stima legittima.

Se i due margini sono dichiarati correttamente, quella proporzione è l'unica che
rende l'errore il più piccolo possibile nel lungo periodo. In una singola
giornata spostarsi un po’ di più o un po’ di meno può dare per caso un
risultato migliore, ma su mille giornate nessun'altra proporzione fa meglio.

Dopo la stima c'è un secondo numero da aggiornare: il margine di errore di ciò
che si è appena scritto. Dopo un conteggio si sa più di prima, quindi il margine
si riduce, e nell'esempio passa da tre pezzi a circa uno; più il conteggio era
preciso, più il margine si riduce. Poi il ciclo ricomincia: si prevede il giorno
successivo, e nel prevedere il margine si allarga di nuovo, perché è passato un
altro giorno di rotture non registrate. Il ciclo ha sempre tre fasi: prevedi,
osserva la misura, correggi in proporzione alla fiducia che hai nei due numeri.
Il procedimento si chiama filtro perché lascia passare l'informazione contenuta
nella misura e trattiene il rumore.

Su un articolo a bassa rotazione, di quelli che restano fermi sullo scaffale
per mesi, il gestionale non ha movimenti da registrare, quindi la previsione è
semplicemente «oggi come ieri». Se inoltre i due margini restano gli stessi
giorno dopo giorno, il guadagno smette di cambiare e si stabilizza su un valore
fisso. La regola diventa allora: la nuova stima è una frazione fissa del
conteggio di oggi più la parte restante della stima di ieri. È esattamente il
lisciamento esponenziale, e [la posizione della sua manopola dipende dal
confronto fra quanto varia la grandezza che si vuole conoscere e quanto sbaglia
lo strumento che la misura]{.pt-matita}.

Perché questo accada, però, qualche rottura non registrata deve continuare a
verificarsi. Se non se ne verificasse nessuna, il margine non tornerebbe mai ad
allargarsi e ogni conteggio peserebbe meno del precedente (la metà, un terzo, un
quarto). La scheda finirebbe allora per indicare la media di tutti i conteggi
fatti, che è un'altra cosa rispetto al lisciamento esponenziale.

Nella scelta del guadagno conta soltanto il rapporto fra i due margini. Se li
raddoppi entrambi, sulla scheda finisce lo stesso numero di prima, e cambia solo
l'intervallo di incertezza scritto accanto. Sbagliare il confronto fra i due
margini, invece, porta a errori in due direzioni opposte. Se si crede il
magazziniere più preciso di quanto sia, la scheda viene riscritta a ogni
conteggio e ne insegue gli errori. Se invece lo si crede meno preciso, si smette
di tenere conto dei suoi conteggi, e la scheda si allontana dalla situazione
reale del magazzino senza che nessuno se ne accorga. L'errore non si vede dalla
scheda, ma dal registro delle sorprese. Con due margini corretti le sorprese
hanno all'incirca la grandezza che quei margini prevedevano, senza essere
sistematicamente più piccole o più grandi, e non formano lunghe sequenze, cioè
molte sorprese verso l'alto una dopo l'altra e poi molte verso il basso.

Tutto questo vale a due condizioni: che la previsione si faccia per somme (i
pezzi di ieri più gli arrivi meno le uscite) e che gli errori siano distribuiti
attorno allo zero, cioè siano tanto in eccesso quanto in difetto. Se qualcuno
sottrae pezzi dal magazzino, gli errori vanno sempre nello stesso verso, e
nessuna scelta del guadagno li corregge: in quel caso è sbagliato il modello,
ed è il modello che va cambiato.

C'è poi un secondo modo in cui il metodo fallisce. Il bancale di stamattina o è
arrivato o non è arrivato, quindi i pezzi sono quaranta oppure cinquanta, e
scrivere quarantacinque con un margine largo è una semplificazione ingannevole,
perché quarantacinque non è mai stato un valore possibile. In questo caso serve
uno strumento diverso: si tengono molte schede in parallelo, una per ogni
ipotesi, e a ogni conteggio si dà più peso a quelle che avevano previsto
meglio, eliminando le peggiori e duplicando le migliori. È il filtro a
particelle, il cui limite è il numero di schede: più grandezze si seguono
insieme, più schede servono.

`````

`````{tab} Superiore

Il modello a **livello locale** è il più semplice modello a spazio di stato che
abbia un'utilità pratica: uno stato scalare che segue una passeggiata aleatoria,
e una misura rumorosa di quello stato,

$$
\ell_t = \ell_{t-1} + w_t, \qquad w_t \sim \mathcal{N}(0, \sigma_\ell^2),
\qquad
x_t = \ell_t + e_t, \qquad e_t \sim \mathcal{N}(0, \sigma_x^2),
$$

dove $w_t$ ed $e_t$ sono indipendenti fra loro, nel tempo e dallo stato iniziale
(per la più debole delle due garanzie del filtro basta che siano incorrelati).
Il livello $\ell_t$ è la stessa grandezza stimata dal lisciamento esponenziale,
e $x_t$ è la serie osservata.

Il **filtro di Kalman** mantiene due quantità, la stima corrente
$\hat{\ell}_{t}$ e la sua varianza $V_t$, e le aggiorna in due fasi. La
**predizione** fa avanzare lo stato di un passo e aumenta l'incertezza,

$$
\hat{\ell}_{t|t-1} = \hat{\ell}_{t-1}, \qquad V_{t|t-1} = V_{t-1} + \sigma_\ell^2 ;
$$

la **correzione** incorpora la misura appena arrivata attraverso il guadagno

$$
K_t = \frac{V_{t|t-1}}{V_{t|t-1} + \sigma_x^2},
\qquad
\hat{\ell}_t = \hat{\ell}_{t|t-1} + K_t\big(x_t - \hat{\ell}_{t|t-1}\big),
\qquad
V_t = (1 - K_t)\,V_{t|t-1} .
$$

La quantità $x_t - \hat{\ell}_{t|t-1}$ è l’**innovazione**, cioè la parte della
misura che il modello non aveva previsto, e $K_t \in (0,1)$ indica quale
frazione dell'innovazione entra nella stima. Il guadagno è grande quando
l'incertezza sulla previsione supera quella della misura, e piccolo nel caso
opposto: esprime un rapporto fra due gradi di fiducia, e non è una costante da
calibrare.

Il filtro offre una garanzia forte. Sotto le ipotesi di linearità e rumore
gaussiano, $\hat{\ell}_t$ è la media della distribuzione a posteriori dello
stato date tutte le osservazioni fino a $t$, quindi è lo stimatore a minimo
errore quadratico medio, e $V_t$ è la sua varianza esatta. Senza gaussianità la
ricorsione resta il migliore fra gli stimatori lineari non distorti, e per
questa seconda garanzia, più debole ma comunque rilevante, bastano media nulla,
varianze note e incorrelazione.

Con $\sigma_\ell^2>0$ e $\sigma_x^2$ costanti, la ricorsione su $V$ converge.
Componendo correzione e predizione si ottiene
$V_{t+1|t} = V_{t|t-1}\sigma_x^2/(V_{t|t-1}+\sigma_x^2) + \sigma_\ell^2$.
Dividiamo per $\sigma_x^2$ e poniamo $v = V_{t|t-1}/\sigma_x^2$ e
$r = \sigma_\ell^2/\sigma_x^2$, il rapporto segnale-rumore, che porta lo stesso
nome nel codice e non ha niente a che vedere con le $r$ variabili esogene del
SARIMAX. L'iterazione diventa $v \mapsto v/(v+1) + r$, che ha derivata
$1/(v+1)^2 \le 1/(1+r)^2 < 1$ su $v \ge r$, regione in cui l'iterazione entra
dopo un passo. Si tratta quindi di una contrazione, e il punto fisso esiste, è
unico ed è attrattivo. La condizione $v = v/(v+1) + r$ dà $v^2 - rv - r = 0$, la
cui unica radice positiva (e $v$, essendo un rapporto di varianze, è positivo) è

$$
v = \frac{r + \sqrt{r^2 + 4r}}{2},
\qquad
K_\infty = \frac{v}{v+1} .
$$

Sostituendo, la ricorsione a regime diventa
$\hat{\ell}_t = K_\infty x_t + (1-K_\infty)\hat{\ell}_{t-1}$, cioè il
lisciamento esponenziale semplice con $\alpha = K_\infty$. La corrispondenza si
inverte in una riga, $r = K_\infty^2/(1-K_\infty)$, ed è una biiezione fra
$(0,\infty)$ e $(0,1)$: a ogni fattore di lisciamento ammissibile corrisponde
uno e un solo rapporto segnale-rumore, e viceversa. [Scegliere il fattore di
lisciamento equivale quindi a dichiarare un'ipotesi sul fenomeno, e non a
provare un numero]{.pt-matita}; per questo i modelli in forma spazio-stato
forniscono, oltre alle stesse previsioni puntuali, anche gli intervalli e un
criterio d'informazione per scegliere fra modelli
{cite}`hyndman2021forecasting`.

Con $\sigma_\ell^2 = 0$ la contrazione viene meno: il guadagno decresce come
$1/t$, la stima diventa la media campionaria dell'intera serie, e non è più un
lisciamento esponenziale.

La generalizzazione è diretta. Un ingresso noto entra nell'equazione di
evoluzione, $\ell_t = \ell_{t-1} + u_t + w_t$ (gli arrivi e le uscite
registrati), e modifica soltanto la predizione, mentre varianze e guadagno
restano invariati. Lo stato diventa un vettore (livello e pendenza, oppure
livello e dodici indici stagionali), la sua evoluzione una matrice, e la misura
una combinazione lineare delle sue componenti. Varianze e guadagno diventano
matrici, e l'unica divisione della formula scalare diventa l'inversione di una
matrice, di dimensione pari al numero di grandezze osservate insieme. È in
questa forma che `statsmodels` stima un ARIMA, la cui classe eredita interamente
dall'impianto in spazio di stato: la verosimiglianza si scrive come prodotto
delle densità delle innovazioni, e il filtro la calcola in una sola passata sui
dati. I modelli ETS della stessa libreria seguono invece la forma a innovazioni
di Hyndman, in cui i fattori di lisciamento sono direttamente i parametri e il
filtro non è necessario.

Il filtro ha tre punti di rottura. Il primo è la linearità. Se lo stato evolve o
viene osservato in modo non lineare, si linearizza il modello attorno alla stima
corrente (filtro esteso) oppure si propaga un piccolo insieme di punti scelti
(filtro *unscented*), ed entrambi i metodi possono divergere quando la non
linearità è forte.

Il secondo punto di rottura sono la gaussianità e l'unimodalità. Il filtro
riassume la posteriore con media e varianza, quindi non può rappresentare un
problema in cui le ipotesi plausibili sono due e lontane fra loro. In quel caso
si usa il **filtro a particelle** {cite}`gordon1993novel`, che rappresenta la
posteriore con un campione pesato. Ogni particella si propaga secondo il modello
e il suo peso viene moltiplicato per la verosimiglianza della misura; poi si
normalizzano i pesi e si ricampiona, per evitare di ritrovarsi con un solo peso
diverso da zero. Il filtro a particelle non richiede né linearità né
gaussianità, e il suo limite è il numero di particelle, che per tenere l'errore
sotto controllo deve crescere molto in fretta con la dimensione dello stato. Per
questo si usa su stati piccoli e non su stati grandi.

Il terzo punto di rottura sono le due varianze, perché $\sigma_\ell^2$ e
$\sigma_x^2$ non si osservano ma si stimano. Le stime del filtro dipendono solo
dal loro rapporto, quindi moltiplicarle entrambe per lo stesso fattore non
cambia le stime, ma cambia gli intervalli. Un rapporto sbagliato, per eccesso o
per difetto, degrada il filtro. La diagnostica corretta non esamina le stime ma
le innovazioni, che sotto il modello corretto sono bianche e hanno varianza
$V_{t|t-1} + \sigma_x^2$: un test di Ljung-Box sulle innovazioni normalizzate è
lo stesso controllo sui residui già visto per l'ARIMA.

`````

Il filtro si scrive in dieci righe di codice. Durante l'esecuzione va osservato
il guadagno, cioè la proporzione con cui la sorpresa entra nella stima: parte da
uno, perché all'inizio non si sa nulla e la prima misura viene presa come vera,
e poi scende fino a stabilizzarsi.

```python
import numpy as np

rng = np.random.default_rng(0)
passi = 300
var_livello, var_misura = 0.05, 1.0        # quanto si muove, quanto sbaglia
livello = np.cumsum(rng.normal(0, np.sqrt(var_livello), passi))
misura = livello + rng.normal(0, np.sqrt(var_misura), passi)

def filtro(x, var_l, var_x, V0=1e6):
    """Predici, guarda, correggi: una passata sola sui dati."""
    stima, V, storia, guadagni = 0.0, V0, [], []
    for xt in x:
        V = V + var_l                      # predico: l'incertezza cresce
        K = V / (V + var_x)                # quanto credo alla misura nuova
        stima = stima + K * (xt - stima)   # correggo, in proporzione a K
        V = (1 - K) * V                    # e l'incertezza scende
        storia.append(stima)
        guadagni.append(K)
    return np.array(storia), np.array(guadagni)

stima, K = filtro(misura, var_livello, var_misura)
print(np.round(K[:6], 4))     # il guadagno dei primi sei passi
print(round(K[-1], 6))        # e quello dell'ultimo

# a regime il guadagno e' l'alfa del lisciamento esponenziale
r = var_livello / var_misura
v = (r + np.sqrt(r * r + 4 * r)) / 2
alfa = v / (v + 1)
print(round(alfa, 6))

ses = np.empty(passi)
ses[0] = misura[0]
for t in range(1, passi):
    ses[t] = alfa * misura[t] + (1 - alfa) * ses[t - 1]
print(round(np.abs(stima[100:] - ses[100:]).max(), 10),   # la distanza massima
      round((1 - alfa) ** 100, 10))                       # e 0,8 alla cento

# quanto serve: radice dell'errore quadratico medio (RMSE) contro il livello
# vero, e il valore che la teoria prevede a regime, cioe' la radice di
# (1 - alfa) * v
rmse = lambda a: float(np.sqrt(np.mean((a - livello) ** 2)))
print(round(rmse(misura), 4), round(rmse(stima), 4),      # misura, filtro
      round(np.sqrt((1 - alfa) * v), 4))                  # e teoria a regime

# e i due modi di sbagliare le due larghezze dichiarate, di 25 volte e di 1000
for fattore in (25, 1000):
    print(fattore,
          round(rmse(filtro(misura, var_livello, var_misura / fattore)[0]), 4),
          round(rmse(filtro(misura, var_livello, var_misura * fattore)[0]), 4))
```

```text
[1.     0.5122 0.3599 0.2907 0.2541 0.2332]
0.2
0.2
2e-10 2e-10
0.9752 0.4171 0.4472
25 0.6608 0.6819
1000 0.9551 1.1446
```

Il guadagno parte da $1$, scende rapidamente ($0{,}51$, $0{,}36$, $0{,}29$,
$0{,}25$, $0{,}23$) e continua a scendere fino a stabilizzarsi su $0{,}2$, il
valore ricavato dalle due varianze dichiarate. Da quel momento il filtro e il
lisciamento esponenziale con il fattore di lisciamento a venti centesimi
producono le stesse stime: dal centesimo passo in poi la differenza non supera
$0{,}0000000002$. Il numero stampato accanto, $0{,}8$ elevato a cento, ha lo
stesso ordine di grandezza, e non per caso. Le due ricorsioni partono da punti
diversi, e la distanza fra loro si riduce di un fattore $0{,}8$ a ogni passo: la
differenza è la memoria del punto di partenza che si esaurisce, non un errore di
arrotondamento del computer.

Il valore vero qui è noto, perché la serie è stata generata appositamente.
Rispetto al valore vero, lo scarto quadratico medio della misura grezza è
$0{,}9752$ e quello del filtro $0{,}4171$, contro un valore teorico a regime di
$0{,}4472$. L'errore del filtro è quindi meno della metà di quello della misura,
senza che il filtro usi alcun dato futuro.

Le ultime due righe mostrano i due modi di sbagliare le varianze. Dichiarando
la varianza della misura venticinque volte più piccola del vero, l'errore sale
a $0{,}6608$, perché il filtro insegue il rumore; dichiarandola venticinque
volte più grande, sale a $0{,}6819$, perché il filtro tiene troppo poco conto
della misura. Con un errore di venticinque volte i due casi quasi si
equivalgono, e su un'altra serie il loro ordine si può invertire; in entrambi
si perde quasi metà del miglioramento, ma si resta comunque sotto lo $0{,}9752$
della misura grezza. Con un errore di mille volte i due casi si separano: il
filtro che ignora la misura supera l'errore della misura grezza ($1{,}1446$
contro $0{,}9752$), mentre l'altro resta appena sotto ($0{,}9551$). Il filtro
che ignora la misura è anche il più insidioso dei due, perché produce una curva
liscia e convincente che si allontana lentamente dalla realtà.

Il filtro di Kalman ha un uso ben più ampio del lisciamento esponenziale, e per
questo trova posto fra i modelli classici. Scritto in forma di spazio di stato,
anche un ARIMA ha uno stato nascosto, che si conosce soltanto attraverso la
serie osservata. Il filtro scorre una volta i dati e calcola dalle innovazioni
quanto il modello è in accordo con la serie osservata, cioè la sua
verosimiglianza, e a partire da questa si cercano i coefficienti. È così che le
librerie stimano un ARIMA. La forma a spazio di stato fornisce inoltre a questi
modelli la forbice attorno alla previsione puntuale, con il filtro oppure, per
i modelli ETS, senza.

## Quando i classici bastano (o battono il deep learning)

Le competizioni M di Spyros Makridakis, presentate nell'apertura, confrontano da
quarant'anni i metodi statistici semplici (ARIMA, Holt-Winters e le medie delle
loro previsioni) con metodi più complessi, e per molti anni hanno visto vincere
i primi. Nella M4 del 2018 vinse un modello ibrido, che conservava una parte di
quei metodi.

La quinta edizione, la M5 del 2020, ha cambiato il quadro su un punto preciso.
Le serie erano quasi quarantatremila: le vendite giornaliere dei negozi
Walmart, organizzate a piramide: il singolo prodotto in un negozio, poi il
reparto, il negozio, lo stato, e ogni livello è la somma di quelli sottostanti
(per questo si parla di serie gerarchiche). Insieme alle vendite erano
disponibili i prezzi e il calendario. Quattro dei primi cinque classificati
usavano alberi potenziati, cioè gli ensemble di alberi decisionali della
{doc}`sezione sui metodi ensemble </MachineLearning/alberi-ensemble>`. Ciascun
modello era addestrato su molte serie insieme, ad esempio tutte quelle di un
negozio o di un reparto, invece che su una alla volta (un cosiddetto modello
globale), e superava nettamente le linee di base statistiche
{cite}`makridakis2022m5`. Quando le serie sono numerose, collegate fra loro e
ricche di informazioni esterne, un modello globale può imparare ciò che un
modello stimato su una sola serie non vede.

I modelli classici restano così difficili da battere per tre ragioni. La prima è
la **robustezza**. Un modello con pochi parametri ha poco spazio per adattarsi
al rumore, e adattarsi al rumore è il modo più sicuro di sbagliare sul futuro,
perché il rumore di domani non è quello di ieri. Ciò che un modello del genere
impara ha quindi buone probabilità di valere anche sui giorni che non ha visto,
anche quando la serie è corta o disturbata.

La seconda ragione è la **frugalità di dati**. Gran parte delle serie reali (le
vendite mensili di un prodotto, i pazienti di un reparto) ha poche decine o
centinaia di osservazioni, troppo poche per addestrare una rete neurale, che
richiede grandi quantità di dati, ma spesso sufficienti per un ARIMA di pochi
parametri.

La terza ragione è l’**interpretabilità**. La frazione con cui il passato pesa
sul futuro, la componente stagionale, la forbice entro cui il modello dichiara
che cadrà il valore vero (l'incertezza dichiarata, filo conduttore
dell'apertura) sono grandezze che un analista legge, discute e difende davanti a
chi deve decidere. I parametri di una rete neurale sono invece milioni, e presi
singolarmente non hanno un significato che si possa difendere. Ne discende una
regola pratica, seguita da chiunque faccia previsioni con rigore: [un modello
classico è la linea di base con cui confrontarsi]{.pt-matita}. Prima si supera
quella, poi si passa al deep learning.

## In pratica: stimare un AR(1) ai minimi quadrati

Stimare un AR(1) non richiede librerie sofisticate, perché si tratta di una
regressione lineare ai minimi quadrati di $x_t$ sul suo ritardo $x_{t-1}$: la
retta che passa più vicino a tutte le coppie (valore di ieri, valore di oggi),
nel senso della {doc}`sezione sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`. Generiamo una serie dal
modello con una frazione $\phi$ nota, verifichiamo di saperla ricostruire e
facciamo una previsione a un passo, tutto in NumPy.

```python
import numpy as np

rng = np.random.default_rng(42)

# --- genera una serie dal modello AR(1): x_t = c + phi * x_{t-1} + rumore ---
phi_vero, c_vero, sigma = 0.6, 4.0, 1.0
n = 500
x = np.zeros(n)
x[0] = c_vero / (1 - phi_vero)                 # parte dalla media di lungo periodo (10)
for t in range(1, n):
    x[t] = c_vero + phi_vero * x[t - 1] + rng.normal(0, sigma)

# --- stima ai minimi quadrati: regredisci x_t su [1, x_{t-1}] ---
y = x[1:]                                       # bersaglio: x_t
Xmat = np.column_stack([np.ones(n - 1), x[:-1]])  # colonne: costante e x_{t-1}
beta, *_ = np.linalg.lstsq(Xmat, y, rcond=None)   # risolve i minimi quadrati
c_hat, phi_hat = beta

print(f"phi vero = {phi_vero:.2f}   phi stimato = {phi_hat:.3f}")
print(f"c vero   = {c_vero:.2f}   c stimato   = {c_hat:.3f}")

# --- previsione one-step dopo l'ultima osservazione ---
x_next = c_hat + phi_hat * x[-1]
print(f"ultima osservazione x_T = {x[-1]:.3f}")
print(f"previsione   x_(T+1)    = {x_next:.3f}")
```

```text
phi vero = 0.60   phi stimato = 0.635
c vero   = 4.00   c stimato   = 3.636
ultima osservazione x_T = 7.363
previsione   x_(T+1)    = 8.315
```

Il $\phi$ stimato vale $0{,}635$ e la costante $3{,}636$: il primo è un po’ alto
e la seconda un po’ bassa, e i due scarti sono legati. Frazione e quota fissa
entrano infatti entrambe nella media di lungo periodo $c/(1-\phi)$, che con
cinquecento osservazioni i minimi quadrati ricostruiscono bene: i valori stimati
danno $3{,}636/(1-0{,}635) = 9{,}96$, contro il $10$ vero.

La previsione a un passo è semplicemente la formula del modello applicata
all'ultimo valore osservato. Ripetendo il passaggio in avanti si possono
prevedere più giorni, e la distanza a cui si guarda si chiama orizzonte. Dal
secondo giorno in poi, però, la formula non parte più da un valore osservato ma
da una previsione, cioè da un numero che può essere già sbagliato, e l'errore si
propaga fino all'ultimo passo. La sezione su validazione e feature riprende il
problema per esteso.

Una sola stima, però, dice che cosa è accaduto questa volta, non come si
comporta il metodo. Per saperlo si ripete la stessa stima ventimila volte, su
ventimila serie generate dalla stessa regola, prima lunghe cinquecento punti e
poi cinquanta, e si osserva dove cade in media $\hat\phi$ e quanto si disperde.

```python
for n_oss in (500, 50):
    rng = np.random.default_rng(0)
    prove = 20_000
    s = np.empty((prove, n_oss))                   # una serie per riga
    s[:, 0] = c_vero / (1 - phi_vero)
    for t in range(1, n_oss):
        s[:, t] = c_vero + phi_vero * s[:, t - 1] + rng.normal(0, sigma, prove)
    ieri, oggi = s[:, :-1], s[:, 1:]           # la regressione di prima
    ieri_c = ieri - ieri.mean(1, keepdims=True)
    oggi_c = oggi - oggi.mean(1, keepdims=True)
    phi_hat = (ieri_c * oggi_c).sum(1) / (ieri_c ** 2).sum(1)
    scarto = phi_hat.mean() - phi_vero
    formula = -(1 + 3 * phi_vero) / n_oss
    print(f"{n_oss:3d} osservazioni: distorsione {scarto:+.4f}, "
          f"formula {formula:+.4f}, errore standard {phi_hat.std():.3f}")
```

```text
500 osservazioni: distorsione -0.0052, formula -0.0056, errore standard 0.036
 50 osservazioni: distorsione -0.0580, formula -0.0560, errore standard 0.124
```

[In media la stima cade sotto il valore vero, e tanto più sotto quanto più la
serie è corta]{.pt-matita}: di circa cinque millesimi con cinquecento
osservazioni, di circa sei centesimi con cinquanta. Accanto alla distorsione
misurata sono stampati il valore previsto dalla formula classica,
$-(1+3\phi)/n$, e l'errore standard, cioè la dispersione della stima attorno
alla propria media.

`````{tab} Elementare

Questo risultato va letto con due cautele.

La prima riguarda il metodo. Tracciare una retta fra punti che vengono da giorni
diversi è un'operazione delicata, perché quei punti non sono indipendenti fra
loro: ciascuno è legato al precedente. Ne potrebbe derivare un problema: la
retta che si ottiene è ragionevole, ma il procedimento che dice *quanto ci si
può fidare* di quella retta assume che i punti siano indipendenti, e dichiara
quindi una precisione che non c'è.

In questo caso, però, il problema non si presenta. In un AR(1) correttamente
specificato, gli scarti fra il valore osservato e quello previsto dalla retta
vera *sono* le scosse casuali del modello, e quelli dalla retta stimata ne
differiscono poco; e le scosse casuali non sono legate fra loro. Il problema si
presenterebbe se in quegli scarti restasse ancora una regolarità, ed è per
questo che esaminarli è un passo da non saltare.

La seconda cautela riguarda la stima che, ripetuta ventimila volte, cade in
media sotto il valore vero. La causa sta nel modo stesso in cui si fa il
calcolo, e le ragioni sono due. La principale è che nessuno conosce il livello
attorno a cui la serie oscilla, e lo si stima con la media degli stessi giorni.
Se per caso in quei giorni la serie è stata quasi sempre sopra il livello vero,
la media stimata è più alta del vero. Misurati rispetto a questa media, che si
è spostata dalla loro parte, i giorni non sembrano più stare a lungo dallo
stesso lato: una parte della somiglianza fra un giorno e il successivo scompare
insieme allo spostamento, e la retta viene un po’ più piatta di quella vera.

C'è anche una ragione minore, che resterebbe pure se il livello fosse noto. Il
valore di ieri, che usiamo come guida per prevedere quello di oggi, contiene
già la scossa di ieri e quelle precedenti, quindi la guida è legata a una parte
degli errori, mentre una regressione ordinaria la vuole indipendente da tutti.
Con cinquecento osservazioni le due cause insieme producono un effetto
trascurabile; con cinquanta tolgono un decimo al valore vero. Molte serie reali
sono corte, e chi legge quel numero deve saperlo.

`````

`````{tab} Superiore

Servono due precisazioni, perché il numero è corretto ma il metodo ha un limite,
che emerge nel regime in cui si trova gran parte delle serie reali.

La prima riguarda l'avvertimento fatto a proposito del SARIMAX («una regressione
lineare ordinaria stimata su dati temporali produce errori standard sbagliati
per i coefficienti»), che qui non si applica: in un AR(1) ben specificato
l'errore è rumore bianco per costruzione, mentre gli errori standard ordinari
diventano inaffidabili quando l'errore ha una struttura.

La seconda riguarda la natura della regressione. Regredire una serie su un suo
valore ritardato non è del tutto una regressione ordinaria, perché il
regressore non è indipendente dall'errore passato, cioè viene meno l'esogeneità
stretta. La stima resta consistente, ma in campione finito è distorta verso il
basso, di circa $(1+3\phi)/n$ quando la media va stimata insieme a $\phi$. Di
questa distorsione, circa $2\phi/n$ viene dalla dipendenza fra regressore ed
errore, e resterebbe anche a media nota; il resto, $(1+\phi)/n$, viene dal
dover stimare la media sugli stessi dati, e con $\phi = 0{,}6$ è la parte
maggiore. Con cinquecento osservazioni la formula dà sei millesimi, con
cinquanta sei centesimi, cioè il 10% del valore vero, e la prova ripetuta
misura $-0{,}005$ e $-0{,}058$.

La distorsione resta inferiore all'errore standard, che con cinquanta
osservazioni è circa il doppio ($0{,}12$). Ripetendo la misura, però, l'effetto
dell'errore standard si attenua nella media, mentre quello della distorsione no,
perché la distorsione va sempre nella stessa direzione: passando da cinquecento
a cinquanta osservazioni, la distorsione cresce da meno di un sesto dell'errore
standard a quasi la metà.

`````

Gli strumenti classici sono ora completi: la decomposizione per capire una
serie, ARIMA e Holt-Winters per prevederla, SARIMAX e VAR per le informazioni
esterne e per più serie insieme, il filtro di Kalman per le misure rumorose,
ACF e PACF per la diagnosi. La {doc}`sezione su validazione e
feature </SerieTemporali/validazione-e-feature>` affronta la domanda finora
lasciata da parte, cioè come si valida un modello di serie temporale senza
usare informazioni dal futuro, e poi come si trasformano le serie in colonne di
una tabella, da fornire ai modelli tabellari già incontrati nel {doc}`capitolo
sul Machine Learning </MachineLearning/overview>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Scomporre una serie vuol dire leggerla come la bolletta della luce: il canone
  di fondo (il trend), la stagione che si ripete ogni anno (la stagionalità) e
  l'imprevisto (il residuo). La stagione può aggiungere sempre la stessa
  quantità (caso additivo) oppure una percentuale, che cresce insieme al giro
  d'affari (caso moltiplicativo): in gelateria, «d'estate 35 mila euro in più»
  contro «d'estate il $78\%$ in più». Il logaritmo riconduce il secondo caso al
  primo.
- Quasi tutti i modelli classici richiedono una serie stazionaria, che oscilli
  sempre allo stesso modo. Per ottenerla ci sono due strade, e la scelta dipende
  da ciò che resta di una scossa: se la scossa si riassorbe si toglie la retta,
  se entra nel livello e vi rimane si usa la variazione da un giorno all'altro.
  Sbagliare strada ha conseguenze: differenziare dove bastava togliere la retta
  crea una regolarità che non c'era, e togliere la retta dove serviva
  differenziare lascia la serie non stazionaria com'era. I due esami che aiutano
  a scegliere, ADF e KPSS, partono da sospetti opposti e si leggono insieme.
- Le memorie sono due: quella dei valori passati (l'autoregressione: domani
  somiglia a oggi, con un rientro verso la media) e quella delle sorprese
  passate (la media mobile: lo sciopero si fa sentire ancora l'indomani). ARIMA
  le usa insieme su una serie differenziata, e SARIMA ripete lo stesso
  procedimento sul calendario {cite}`box2015time`. La memoria delle sorprese
  dura quanto le si dice di durare, e quando si esaurisce la previsione diventa
  una linea piatta, a meno di fornire al modello i dati veri man mano che
  arrivano. Dove c'è anche la memoria dei valori, invece, la previsione si
  avvicina lentamente al giorno normale.
- Gli ordini del modello si leggono dai grafici ACF e PACF solo nei casi da
  manuale. Nella pratica si provano tutte le combinazioni e si sceglie con
  l’AIC, che tiene conto insieme di quanto il modello spiega e di quanti
  parametri usa, e che sotto le due unità di differenza non preferisce nessun
  modello. Poi si esaminano gli errori: se contengono ancora una regolarità, il
  modello se l'è lasciata sfuggire.
- Le informazioni esterne entrano in un SARIMAX, purché se ne conosca il valore
  futuro; se più serie si influenzano a vicenda, si usa un VAR. La «causalità di
  Granger» dice che il passato di una serie aiuta a prevederne un'altra, non che
  la provochi: le vendite di gelato e quelle di condizionatori si prevedono a
  vicenda, ma a farle salire è il caldo.
- Il lisciamento esponenziale è una media in cui il peso del passato si riduce a
  ritmo costante; con livello, tendenza e stagione prende il nome di
  Holt-Winters.
- Il filtro di Kalman prevede, osserva la misura e corregge in proporzione alla
  fiducia che ha nella previsione e nella misura; su una grandezza che varia a
  caso diventa il lisciamento esponenziale, di cui spiega la manopola. L'errore
  tipico è dichiarare lo strumento più o meno preciso di quanto sia, e lo si
  riconosce dalle sorprese, che con margini corretti hanno la grandezza
  prevista. Il filtro funziona finché la previsione si fa per somme, gli errori
  sono tanto in eccesso quanto in difetto e le ipotesi plausibili non sono due,
  lontane fra loro.
- I modelli classici sono robusti, richiedono poche osservazioni e si possono
  spiegare a chi deve decidere: nelle competizioni M restano una linea di base
  molto difficile da battere, anche se nella M5, con serie numerose, collegate
  e ricche di informazioni esterne, hanno vinto modelli globali appresi dai
  dati. Prima si supera la linea di base, poi si passa al deep learning
  {cite}`hyndman2021forecasting`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La decomposizione separa una serie in trend, stagionalità e residuo, in forma
  additiva ($x_t = T_t + S_t + R_t$, con oscillazioni di ampiezza costante) o
  moltiplicativa ($x_t = T_t \times S_t \times R_t$, con ampiezza proporzionale
  al livello). La forma moltiplicativa si linearizza con il logaritmo, purché al
  ritorno si ricordi che esponenziare dà la mediana e non la media.
- Quasi tutti i modelli classici richiedono la stazionarietà, e lo strumento
  dipende dal tipo di non stazionarietà: si differenzia ($\nabla x_t = x_t -
  x_{t-1}$) contro un trend stocastico e si detrendizza contro un trend
  deterministico. Ciascuna operazione sbaglia nel caso che l'altra risolve.
  Differenziare un trend deterministico è una differenziazione di troppo e, con
  rumore bianco attorno alla retta, produce $\rho_1 = -0{,}5$, varianza doppia
  e $\theta$ sul bordo della regione di invertibilità; detrendizzare una radice
  unitaria lascia la serie non stazionaria. La stazionarietà si verifica con
  ADF e KPSS, che hanno ipotesi nulle opposte. ACF e PACF identificano gli
  ordini sui processi puri: la PACF si annulla dopo il ritardo $p$ di un AR,
  l'ACF dopo il ritardo $q$ di un MA, dove «annullarsi» vuol dire cadere entro
  $\pm 1{,}96/\sqrt{n}$, una banda puntuale. Su un ARMA nessuna delle due si
  annulla, e gli ordini si scelgono con una griglia.
- AR($p$) spiega il valore con i $p$ valori passati, MA($q$) con i $q$ errori
  passati; ARIMA($p,d,q$) unisce i due modelli sulla serie differenziata $d$
  volte, e SARIMA aggiunge i termini stagionali al ritardo $m$
  {cite}`box2015time`.
- Un MA($q$) non prevede oltre $q$ passi: per $h > q$ la somma
  $\sum_{i=h}^{q}\theta_i\varepsilon_{T+h-i}$ è vuota e la previsione vale
  $\mu$, cioè è una retta orizzontale al livello medio. Il rimedio, chiedere al
  più $q$ passi alla volta reinserendo le osservazioni vere, vale solo se i
  dati arrivano prima della previsione successiva; altrimenti quell'orizzonte
  resta scoperto. La regola riguarda l'MA puro: in un ARMA causale la parte
  autoregressiva fa convergere la previsione a $\mu$ in modo geometrico, senza
  linea piatta.
- La procedura ha tre passi: rendere stazionaria la serie (fissando $d$),
  scegliere $(p,q)$ minimizzando l’AIC $= 2k - 2\ln\hat L$ su una griglia
  (sotto $\Delta = 2$ nessuna preferenza, e una stima non giunta a convergenza
  ha un AIC inaffidabile), e verificare che i residui non siano autocorrelati,
  con il test di Ljung-Box (calcolato con $\ell - (p+q)$ gradi di libertà,
  perché omettere la correzione aumenta sempre il $p$-value), e che siano
  normali, con il Q-Q plot. Nel test di Ljung-Box si spera di non rifiutare
  l'ipotesi nulla, al contrario di quanto accade con l'ADF. L'AIC è una
  quantità relativa, confrontabile solo a parità di dati, ed è per questo che
  $d$ e le trasformazioni non entrano nella griglia.
- SARIMAX aggiunge variabili esogene (è una regressione il cui errore ha a sua
  volta una struttura temporale), ma richiede di conoscerne i valori futuri.
  VAR($p$) modella $N$ serie insieme, con $pN^2$ parametri: se i ritardi
  incrociati non aiutano, il modello resta lecito (e con innovazioni correlate
  nello stesso istante aggiunge ancora qualcosa), ma quei parametri vanno
  stimati comunque. Se i ritardi incrociati servano lo dice il test di Granger,
  che è un test di esclusione su quei coefficienti, non un test di validità del
  modello, e che misura la precedenza predittiva, non la causalità.
- Il lisciamento esponenziale pesa il passato con pesi che decadono
  esponenzialmente: SES (solo livello), Holt (livello e trend), Holt-Winters
  (livello, trend e stagionalità), e nella forma ETS anche il trend smorzato per
  gli orizzonti lunghi. Il SES coincide con un ARIMA(0,1,1) con
  $\theta = \alpha - 1$.
- Il filtro di Kalman alterna predizione ($V_{t|t-1} = V_{t-1} + \sigma_\ell^2$)
  e correzione con guadagno $K_t = V_{t|t-1}/(V_{t|t-1}+\sigma_x^2)$: fornisce
  la media a posteriori esatta sotto linearità e gaussianità, e senza
  gaussianità il migliore stimatore lineare non distorto. Sul modello a livello
  locale il guadagno converge e la ricorsione diventa il SES con
  $\alpha = K_\infty$, in corrispondenza biunivoca con il rapporto
  $\sigma_\ell^2/\sigma_x^2$. Il filtro fallisce con la non linearità (si usa
  allora il filtro esteso o *unscented*), con la posteriore multimodale (si usa
  il filtro a particelle, il cui costo cresce in fretta con la dimensione dello
  stato) e con un rapporto mal stimato fra le due varianze, che si diagnostica
  dalle innovazioni.
- I modelli classici sono robusti, frugali di dati e interpretabili: nelle
  competizioni M restano una linea di base molto difficile da battere, anche se
  nella M5, su serie gerarchiche collegate e ricche di covariate, hanno vinto
  modelli globali appresi (alberi potenziati). Prima si supera la linea di base,
  poi si passa al deep learning {cite}`hyndman2021forecasting`.
```

`````

[^senso-debole]: La stazionarietà descritta nel testo è quella *in senso
    debole*, così chiamata perché riguarda soltanto la media, l'ampiezza delle
    oscillazioni e le somiglianze *lineari* fra coppie di istanti; perché la
    definizione abbia senso, queste quantità devono esistere, cioè
    $\mathbb{E}[X_t^2] < \infty$. La versione forte richiede di più: comunque si
    scelga un insieme di istanti, la loro distribuzione congiunta non deve
    cambiare se l'insieme viene spostato in avanti nel tempo. Nella pratica la
    versione forte non si usa quasi mai, e non implica quella debole: un
    processo con code molto pesanti può essere stazionario in senso forte senza
    avere una varianza da mantenere costante.
