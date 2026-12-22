---
titolo_ricerca: "SDE e ODE: la diffusione come equazione continua"
descrizione: "Che cosa succede alla diffusione quando i passi diventano
  infiniti: l'equazione in avanti e all'indietro, e la strada deterministica
  senza estrazioni."
---
# Il limite continuo: una sola equazione, in avanti e all'indietro

Nel 1982 Brian Anderson, ingegnere del controllo automatico, pubblica su una
rivista dedicata ai processi stocastici (cioè casuali) un articolo di
quattordici pagine intitolato *Reverse-time diffusion equation models*
{cite}`anderson1982reverse`. Il problema che studia è di tutt'altro genere
rispetto alla generazione di immagini: dato un segnale rumoroso osservato fino
a un certo istante, stimare che cosa sia successo prima. Il risultato che
ottiene, però, vale in generale: [un processo casuale che si diffonde in avanti
nel tempo si può percorrere anche all'indietro, e l'equazione del ritorno è
quella dell'andata più un termine correttivo]{.pt-matita}.

Il termine correttivo è il gradiente del logaritmo della densità dei dati
rumorosi, $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$, detto **punteggio**
(*score*). In ogni punto il punteggio indica la direzione in cui la densità
cresce più rapidamente, cioè quella in cui i dati si fanno più fitti. La rete
di DDPM stima la stessa quantità, a meno di un fattore, quando predice il
rumore: è il «verso della salita» della mappa di colline nella {doc}`sezione
su come funziona la diffusione </ModelliDiffusione/come-funziona>`.

Per quasi quarant'anni il risultato di Anderson resta un fatto tecnico,
confinato alla teoria del filtraggio stocastico. Nel 2020 si riconosce che
rovinare un'immagine con del rumore è una diffusione in avanti, che generare
un'immagine vuol dire percorrere quella diffusione all'indietro, e che il
termine correttivo è l'unica cosa che una rete debba imparare
{cite}`song2021score`.

Il passaggio dai mille passi di DDPM al tempo continuo porta vantaggi
sostanziali. Anzitutto le due tradizioni della diffusione, quella di DDPM e
quella dei modelli *score-based*, diventano due casi particolari della stessa
equazione. Accanto al percorso casuale ne compare poi uno deterministico, che
produce immagini con la stessa distribuzione; infine le quattro grandezze che
una rete può imparare a predire si rivelano quattro modi di scrivere lo stesso
oggetto.

## Che cosa resta quando i passi diventano infiniti

`````{tab} Elementare

Finora abbiamo visto una sola procedura per rovinare un'immagine, quella di
DDPM: a ogni passo attenua un po’ l'immagine e le aggiunge un pizzico di
rumore. Nello stesso periodo ne è nata un'altra, che lascia l'immagine com'è e
le versa sopra un rumore sempre più forte. Le due procedure sembrano diverse,
ma scritte una sotto l'altra hanno la stessa forma: il nuovo valore è quello
vecchio, più uno spostamento sistematico, più uno scossone estratto a caso.
Cambia soltanto quanto valgono questi due termini.

Ora applichiamo la stessa procedura un milione di volte invece di mille, con
passi mille volte più corti. Al limite si ottiene una descrizione continua:
invece di dire «a ogni passo fai così», si dice «in ogni istante il valore si
sposta un po’ in questa direzione e trema un po’ con questa intensità». Lo
spostamento si chiama **deriva** e dice in quale direzione il valore è
trascinato; il tremore si chiama **diffusione** e dice quanto il valore
oscilla. Una regola di questo tipo, che descrive come una grandezza cambia
istante per istante, in matematica si chiama equazione differenziale. La sua
soluzione non è un numero, come per le equazioni studiate a scuola, ma un
intero percorso.

Il tremore ha un comportamento che sorprende: gli scossoni si accumulano più
lentamente degli spostamenti ordinari. Chi fa mille passi da un metro,
ciascuno in una direzione scelta a caso, finisce a una trentina di metri dal
punto di partenza, non a un chilometro. Allo stesso modo, cento scossoni da un
centimetro allontanano di una decina di centimetri, non di un metro: gli
scossoni verso destra e quelli verso sinistra si compensano in gran parte, e
lo spostamento che resta cresce come la radice quadrata del numero di scossoni
(la radice di cento è dieci), non come il loro numero.

Per questo, nella procedura, il tremore di un passo è proporzionale alla radice
quadrata della durata del passo, mentre la deriva è proporzionale alla durata
stessa. Se si divide lo stesso intervallo di tempo in passi sempre più corti,
le derive dei singoli passi si sommano e danno sempre lo stesso spostamento;
gli scossoni, che si sommano «a radice», danno sempre lo stesso tremore
complessivo, che non diventa né nullo né infinito.

La stessa regola spiega perché la media di molte misure diventa stabile: la
dispersione della loro somma cresce come la radice del loro numero, e quindi
la media, che è la somma divisa per quel numero, ha una dispersione che
diminuisce come l'inverso della radice.

Passare al continuo conviene per una ragione pratica: [nel continuo la
procedura si descrive con due sole funzioni del tempo]{.pt-matita}, la deriva e
la diffusione. Tutte le varianti proposte negli anni si ottengono scegliendo
queste due funzioni, e al posto di una famiglia di metodi diversi resta una
sola equazione.

`````

`````{tab} Superiore

Su una griglia temporale di passo $\Delta t$, i due schemi di iniezione del
rumore si scrivono nella forma comune

$$
\mathbf{x}_{t+\Delta t} \;\approx\; \mathbf{x}_t
+ \mathbf{f}(\mathbf{x}_t, t)\,\Delta t
+ g(t)\sqrt{\Delta t}\;\boldsymbol{\epsilon}_t ,
\qquad \boldsymbol{\epsilon}_t\sim\mathcal{N}(\mathbf{0},\mathbf{I}),
$$

dove $\mathbf{f}$ è la **deriva**, una funzione vettoriale dello stato e del
tempo, e $g$ è il **coefficiente di diffusione**, una funzione scalare del solo
tempo. La radice di $\Delta t$ discende dalla natura del processo, e non da
una scelta di notazione: gli incrementi di un processo di Wiener hanno varianza
proporzionale al tempo trascorso, e quindi deviazione standard proporzionale
alla sua radice.

Per $\Delta t\to 0$ la ricorrenza converge all'equazione differenziale
stocastica (SDE) in avanti

$$
\mathrm{d}\mathbf{x}(t) = \mathbf{f}(\mathbf{x}(t),t)\,\mathrm{d}t
+ g(t)\,\mathrm{d}\mathbf{w}(t),
\qquad \mathbf{x}(0)\sim p_{\text{dati}},
$$

dove $\mathbf{w}(t)$ è un **processo di Wiener** standard: parte da zero, ha
incrementi indipendenti, e l'incremento $\mathbf{w}(t)-\mathbf{w}(s)$ è
gaussiano con media nulla e varianza $t-s$. Le sue traiettorie sono continue
ovunque e non sono derivabili in alcun punto; per questo il simbolo
$\mathrm{d}\mathbf{w}$ non si può dividere per $\mathrm{d}t$.

[Ciò che rende trattabile tutto il resto è la scelta di una deriva
lineare]{.pt-matita}, $\mathbf{f}(\mathbf{x},t) = f(t)\,\mathbf{x}$ con $f$
scalare. Sotto questa ipotesi il processo, condizionato al dato iniziale,
resta gaussiano a ogni istante, e il **nucleo di perturbazione**
(*perturbation kernel*) ha forma chiusa:

$$
p_t(\mathbf{x}_t\mid\mathbf{x}_0)
= \mathcal{N}\!\big(\mathbf{x}_t;\; \alpha_t\,\mathbf{x}_0,\;
\sigma_t^2\,\mathbf{I}\big),
\qquad
\alpha_t = \exp\!\left(\int_0^t f(u)\,\mathrm{d}u\right),
$$

$$
\sigma_t^2 = \alpha_t^2 \int_0^t \frac{g^2(s)}{\alpha_s^2}\,\mathrm{d}s .
$$

Le due formule sono le soluzioni delle equazioni della media e della varianza
del processo lineare, $\dot m = f(t)\,m$ e $\dot v = 2f(t)\,v + g^2(t)$, con
$m(0) = \mathbf{x}_0$ e varianza per componente $v(0) = 0$. In queste formule
$\alpha_t$ misura quanto resta del dato di partenza, e $\sigma_t^2$ è la
varianza del rumore accumulato.

Queste due lettere sono quelle della letteratura sul tempo continuo, e nella
{doc}`sezione su come funziona la diffusione </ModelliDiffusione/come-funziona>`
avevano un altro significato: là $\alpha_t = 1-\beta_t$ era il quadrato del
fattore di attenuazione di un solo passo, e $\sigma_t$ la deviazione standard
del rumore nuovo aggiunto nel passo inverso. Per il processo di DDPM, che
appartiene alla famiglia VP (quella che conserva la varianza), la
corrispondenza fra le due notazioni è $\alpha_t = \sqrt{\bar{\alpha}_t}$ e
$\sigma_t = \sqrt{1-\bar{\alpha}_t}$. Nel tempo continuo vale il significato
nuovo.

La forma chiusa ha una conseguenza pratica, che spiega perché questi modelli si
addestrano in tempi ragionevoli: il campionamento di $\mathbf{x}_t$ è **senza
simulazione** (*simulation-free*). Per ottenere $\mathbf{x}_t$ a un istante
qualsiasi non occorre integrare l'equazione passo per passo: basta estrarre
$\boldsymbol{\epsilon}$ e calcolare $\mathbf{x}_t = \alpha_t\mathbf{x}_0 +
\sigma_t\boldsymbol{\epsilon}$.

`````

## Le due famiglie: chi lascia esplodere la varianza e chi la conserva

Una volta scelte la deriva e la diffusione, il processo è determinato. Le due
tradizioni della diffusione corrispondono a due scelte diverse di queste
funzioni, e i loro nomi dicono che cosa succede alla varianza dei dati lungo
il processo.

`````{tab} Elementare

La prima famiglia lascia l'immagine com'è e le versa sopra un rumore sempre più
forte. Non c'è alcuna deriva: il dato resta dov'è, e intorno a esso la nuvola
dei valori possibili si allarga senza limite. Alla fine il rumore è così forte
che dell'immagine non si distingue più nulla, anche se l'immagine è ancora lì,
sepolta sotto il rumore. Il nome della famiglia, *variance exploding*,
descrive questo comportamento: la varianza, cioè la larghezza della nuvola
misurata al quadrato, esplode.

La seconda famiglia, invece, attenua l'immagine mentre aggiunge rumore, e lo
fa in proporzioni precise: tanto segnale toglie, tanto rumore aggiunge,
contando i quadrati come nella tazza di caffè e latte. In questo modo la
larghezza complessiva della nuvola resta sempre più o meno uguale a uno. È la
procedura di DDPM, e anche il nome di questa famiglia, *variance preserving*,
dice che cosa succede: la varianza si conserva.

In pratica, le due famiglie si distinguono per la scala dei numeri con cui la
rete lavora. Nella prima i valori diventano enormi verso la fine del processo,
e la rete deve trattare numeri che variano di ordini di grandezza; nella
seconda i valori restano sempre attorno a uno, e per una rete neurale è la
condizione più comoda. La seconda famiglia mantiene i valori in quella fascia
senza alcun intervento; chi usa la prima deve riscalarli prima di passarli alla
rete, e una volta fatto il riscalamento il vantaggio della seconda scompare.

Eppure [le due famiglie sono la stessa equazione, con due scelte diverse
della deriva e della diffusione]{.pt-matita}. Prima del 2020 erano due
letterature separate, con due vocabolari e due insiemi di tecniche; nel tempo
continuo la separazione viene meno.

`````

`````{tab} Superiore

**Variance Exploding (VE), la famiglia dei modelli score-based.** La deriva è
nulla, e il coefficiente di diffusione cresce secondo lo schedule del rumore
scelto:

$$
\mathbf{f}(\mathbf{x},t) = \mathbf{0},
\qquad
g(t) = \sqrt{\frac{\mathrm{d}\sigma^2(t)}{\mathrm{d}t}} ,
$$

da cui $\alpha_t = 1$ e $\sigma_t^2 = \sigma^2(t) - \sigma^2(0)$, che per
$\sigma(0)$ piccolo vale quasi $\sigma^2(t)$: il segnale resta intatto e il
rumore cresce senza limite. Di conseguenza la marginale terminale non tende ad
alcuna distribuzione fissa, e come distribuzione a priori (*prior*) si usa
$\mathcal{N}(\mathbf{0},\sigma_{\max}^2\mathbf{I})$, con $\sigma_{\max}$
dell'ordine della massima distanza fra due dati.

**Variance Preserving (VP), la famiglia di DDPM.**

$$
\mathbf{f}(\mathbf{x},t) = -\tfrac{1}{2}\beta(t)\,\mathbf{x},
\qquad
g(t) = \sqrt{\beta(t)} ,
$$

da cui

$$
\alpha_t = \exp\!\left(-\tfrac{1}{2}\int_0^t \beta(u)\,\mathrm{d}u\right),
\qquad
\sigma_t^2 = 1 - \alpha_t^2 ,
$$

cioè $\alpha_t^2+\sigma_t^2 = 1$ per ogni $t$. Se i dati hanno varianza
unitaria, la conservano lungo tutta la traiettoria, e la marginale terminale
tende a $\mathcal{N}(\mathbf{0},\mathbf{I})$. Il legame con la notazione
discreta di DDPM resta $\alpha_t = \sqrt{\bar{\alpha}_t}$.

Esiste anche una variante **sub-VP**, che usa la stessa deriva con
$g^2(t)=\beta(t)\,(1-\alpha_t^4)$, da cui $\sigma_t^2=(1-\alpha_t^2)^2$. La
sua varianza resta a ogni istante al di sotto di quella della VP, e
nell'articolo che la introduce produce verosimiglianze migliori di quelle della
VP.

Il rapporto fra le ampiezze $\alpha_t/\sigma_t$ misura quanto segnale resta
rispetto al rumore. La letteratura chiama **rapporto segnale/rumore** il suo
quadrato, cioè il rapporto fra le potenze:
$\mathrm{SNR}(t) = \alpha_t^2/\sigma_t^2$. Le tre famiglie si distinguono
soltanto per come fanno decrescere questo rapporto e per come riscalano lo
stato lungo il percorso. Da questa osservazione parte la riformulazione di
Karras e colleghi {cite}`karras2022elucidating`, che tratta la scala come una
riparametrizzazione libera e descrive tutte le varianti in un unico spazio di
progetto (*design space*).

`````

Verifichiamo ora che il limite continuo sia corretto, con venti righe di
codice: si simula l'equazione a piccoli passi e si confronta la distribuzione
dei campioni ottenuti con quella prevista dalla forma chiusa.

```python
import numpy as np

rng = np.random.default_rng(0)

# programma di rumore VP, lo stesso di DDPM in versione continua
B_MIN, B_MAX, T = 0.1, 20.0, 1.0
beta = lambda t: B_MIN + t * (B_MAX - B_MIN)
alpha = lambda t: np.exp(-0.5 * (B_MIN * t + 0.5 * (B_MAX - B_MIN) * t**2))
sigma = lambda t: np.sqrt(1 - alpha(t)**2)

# dati: due sole possibilita', cosi' tutto il resto e' calcolabile a mano
MODI = np.array([-1.5, 1.5])
x0 = rng.choice(MODI, size=20000)

# 1) l'equazione simulata a piccoli passi
N = 1000
dt = T / N
x = x0.copy()
fotografie = {}
for k in range(N):
    t = k * dt
    x = (x - 0.5 * beta(t) * x * dt
         + np.sqrt(beta(t) * dt) * rng.normal(size=x.shape))
    if k + 1 in (N // 4, N // 2, N):
        fotografie[(k + 1) * dt] = x.copy()

# 2) la stessa cosa in forma chiusa, senza simulare niente
print("  t     simulata          forma chiusa")
for t, xs in fotografie.items():
    chiusa = alpha(t) * x0 + sigma(t) * rng.normal(size=x0.shape)
    print(f"{t:5.2f}   {xs.mean():+.3f} {xs.std():.3f}     "
          f"{chiusa.mean():+.3f} {chiusa.std():.3f}")
# ->  0.25   +0.002 1.282     -0.001 1.286
# ->  0.50   -0.005 1.048     -0.015 1.051
# ->  1.00   +0.005 0.999     +0.008 0.995
```

La media e la larghezza coincidono a ogni istante, e i valori della forma
chiusa, nelle ultime due colonne, si ottengono senza fare mille passi: bastano
una moltiplicazione e una somma. Si noti che a $t=0{,}25$ la larghezza
(deviazione standard) vale $1{,}28$ e non $1$, perché i dati di partenza hanno
già una dispersione propria: sono due punti a distanza di tre l'uno dall'altro.

## L'equazione all'indietro, e il suo unico ingrediente ignoto

`````{tab} Elementare

Riavvolgere una diffusione sembra impossibile, e per una singola traiettoria lo
è davvero: il fumo uscito da un camino non rientra, e da una nuvola di fumo non
si può ricostruire la scintilla che l'ha prodotta. Il risultato di Anderson
afferma una cosa più sottile e più utile: [la singola traiettoria non si può
riavvolgere, ma la distribuzione sì]{.pt-matita}. Non si può sapere da quale
scintilla venga una certa nuvola di fumo; si può però costruire un processo
che, partendo da nuvole di fumo, produce scintille distribuite come quelle
vere.

L'equazione all'indietro ha la stessa forma di quella in avanti, con un termine
in più: in ogni punto, oltre alla deriva e al tremore, agisce una spinta
diretta verso le zone in cui i dati sono più densi. Questa spinta è il
punteggio, cioè il verso della salita sulla mappa di colline, ed è l'unico
elemento ignoto dell'equazione. Abbiamo infatti scelto noi la deriva e il
tremore, quando abbiamo deciso come rovinare le immagini, e quindi li
conosciamo con precisione: la spinta è la sola cosa che la rete deve imparare.

Anche andando all'indietro si continua ad aggiungere rumore. Può sembrare
assurdo, visto che si sta cercando di ripulire l'immagine, ma la spinta e il
rumore lavorano insieme. La spinta attira il valore verso le zone dense, cioè
verso i dati, mentre il rumore gli permette di esplorare invece di precipitare
sul primo punto favorevole. Il tremore, poi, si attenua man mano che si
procede: all'inizio del ritorno è forte e il valore vaga, verso la fine è quasi
nullo e a guidare è soltanto la spinta.

Questo procedimento somiglia a un metodo classico per estrarre punti da una
distribuzione complicata, la dinamica di Langevin: si cammina verso le zone
dense tremando un po’, e alla lunga i punti visitati si distribuiscono come si
desiderava.

Nella diffusione, però, la mappa delle zone dense non resta ferma. All'inizio
del ritorno è larga e sfocata, perché i dati sono ancora coperti di rumore, e
diventa più nitida man mano che il rumore diminuisce: i punti si raccolgono
verso i dati mentre la mappa si stringe attorno a loro.

`````

`````{tab} Superiore

Il teorema di Anderson afferma che il processo associato alla SDE in avanti,
percorso a ritroso nel tempo, è a sua volta una diffusione, retta
dall'equazione

$$
\mathrm{d}\bar{\mathbf{x}}(t) =
\Big[\mathbf{f}(\bar{\mathbf{x}}(t),t)
- g^2(t)\,\nabla_{\mathbf{x}}\log p_t(\bar{\mathbf{x}}(t))\Big]\mathrm{d}t
+ g(t)\,\mathrm{d}\bar{\mathbf{w}}(t),
\qquad
\bar{\mathbf{x}}(T)\sim p_{\text{prior}},
$$

che si integra da $t=T$ a $t=0$ (quindi con $\mathrm{d}t<0$), dove
$\bar{\mathbf{w}}$ è un processo di Wiener nel tempo invertito. Il termine
$\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ è il punteggio (*score*) della
marginale all'istante $t$, cioè il gradiente rispetto a $\mathbf{x}$ del
logaritmo della densità dei dati rumorosi.

Il risultato è forte, e richiede ipotesi precise.
Supponiamo che la SDE all'indietro parta da $\bar{\mathbf{x}}(T)\sim p_T$, la
marginale vera dell'istante finale, e che $\mathbf{f}$, $g$ e $p_t$ siano
abbastanza regolari da garantire alle due equazioni una soluzione unica.
Allora le marginali del processo invertito coincidono a ogni istante con
quelle del processo in avanti, come uguaglianza esatta e non come
approssimazione asintotica.

In pratica si parte da $p_{\text{prior}}$, che coincide con $p_T$ solo al
limite, e si usa un punteggio stimato: sono questi due scarti, insieme
all'errore di discretizzazione, a rendere la distribuzione dei campioni
diversa da quella dei dati. Le singole traiettorie, invece, non corrispondono
a quelle del processo in avanti, e per questo il generatore non ricostruisce
l'immagine da cui il rumore era partito.

[Nell'equazione all'indietro il termine ignoto è uno solo]{.pt-matita}: scelti
$\mathbf{f}$ e $g$, il resto della dinamica è determinato dal punteggio.
Imparare il punteggio, inoltre, è il problema che DDPM ha già risolto in forma
discreta: il predittore che minimizza la loss quadratica sul rumore è la
media condizionata $\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_t]$, e
questa media vale
$-\sigma_t\nabla\log p_t(\mathbf{x}_t)$.

**La lettura come dinamica di Langevin.** Ponendo $\mathbf{f}\equiv\mathbf{0}$
e riparametrizzando il tempo con $s := T-t$, la SDE all'indietro diventa

$$
\mathrm{d}\bar{\mathbf{x}}_s
= 2\tau(s)\,\nabla\log \pi_s(\bar{\mathbf{x}}_s)\,\mathrm{d}s
+ \sqrt{2\tau(s)}\,\mathrm{d}\mathbf{w}_s,
\qquad
\tau(s) := \tfrac{1}{2}g^2(T-s),
$$

dove $\pi_s := p_{T-s}$ è la densità bersaglio a quell'istante.

L'equazione ha la forma della dinamica di Langevin con cui campionano i
{doc}`modelli a energia </ModelliEnergia/oltre-la-partizione>`, con due
differenze. La prima è che la densità bersaglio cambia a ogni istante invece di
restare fissa: $\pi_s$ parte larga e si stringe verso i dati man mano che il
rumore scende. È questo l’*annealing*: quello dei livelli di rumore di Song ed
Ermon, non quello di una temperatura.

La seconda differenza è che la deriva vale il doppio di quella di Langevin, che
a parità di diffusione richiede $\tau\nabla\log\pi$. Lo scarto è sostanziale:
con il bersaglio fermo, questa equazione avrebbe come distribuzione
stazionaria $\pi^2$ e non $\pi$, e la dinamica di Langevin vera, dove serve, si
aggiunge a parte come correttore.

Il fattore $\tau(s)$, invece, ha in comune con una temperatura soltanto la
lettera. Moltiplica insieme la deriva e la varianza del rumore, e quindi ne
lascia invariato il rapporto, che nella dinamica di Langevin è la grandezza da
cui dipende la temperatura. Per questo il suo unico effetto è cambiare la
velocità dell'orologio.

In definitiva, quella che nei modelli a energia è una catena lunghissima, da
far procedere finché non si mescola, nella diffusione diventa un percorso
guidato di durata prefissata.

`````

## La strada deterministica, quella che non estrae niente a caso

Il ritorno dato dall'equazione di Anderson è casuale. Resta da capire se la
casualità sia davvero necessaria.

`````{tab} Elementare

Una folla è sparpagliata in una piazza, e ci sono due modi di riportarla a
casa. Il primo dà a ciascuno una spinta verso casa e lo lascia anche barcollare
un po’. Il secondo assegna a ogni punto della piazza una direzione precisa e
chiede a tutti di seguirla senza sbandare. Nei due modi una stessa persona
segue percorsi diversissimi; tuttavia si può fare in modo che la folla, nel
suo insieme, sia sparpagliata allo stesso modo in ogni istante, con la stessa
densità in ogni punto della piazza.

Questo secondo modo esiste, e si ottiene dal primo togliendo il barcollamento e
dimezzando la spinta: [la metà della spinta è esattamente quanto serve a
sostituire il rimescolamento che si è tolto]{.pt-matita}. Da questa
costruzione seguono tre conseguenze.

*Si può percorrere nei due sensi.* Senza casualità il percorso è una linea
tracciata, e la strada che porta dai dati al rumore è la stessa che riporta dal
rumore ai dati. Ogni immagine ha quindi il suo rumore, quello da cui la si
ottiene, e lo si può trovare percorrendo la strada al contrario. In questo modo
si modifica un'immagine esistente invece di generarne una da zero: la si
riporta indietro fino al suo rumore, si cambia qualcosa nella richiesta e la si
riporta avanti.

*Si può dire quanto è probabile un'immagine.* Lungo una strada tracciata si
può registrare di quanto lo spazio si allarga e si stringe, e questa quantità è
precisamente il {doc}`determinante </Matematica/determinante-e-volume>`, cioè la
misura di quanto una trasformazione dilata lo spazio. La probabilità serve a
valutare il modello nel suo insieme: davanti a fotografie vere che non ha mai
visto, il modello migliore è quello che le giudica più probabili. Lungo la
strada casuale questo calcolo non si può fare.

*Servono meno passi.* Le traiettorie senza barcollamento sono lisce, e una
curva liscia si approssima bene con pochi segmenti; le traiettorie casuali,
invece, sono frastagliate e richiedono passi corti. Per questo quasi tutti i
generatori veloci di oggi percorrono la strada deterministica, come descrive la
{doc}`sezione sui campionatori veloci </ModelliDiffusione/campionatori-veloci>`.

La strada tracciata ha però un limite, che si vede quando la spinta non è
quella esatta ma quella imparata dalla rete, cioè sempre. Lungo di essa un
errore commesso a metà percorso resta e si trascina fino in fondo.
Su quella casuale, invece, il barcollamento rimescola la folla a ogni passo, e
ogni rimescolamento la riporta un po’ più vicino alla densità che dovrebbe
avere in quel momento, cancellando in parte gli errori precedenti.

Per questo, con una spinta imperfetta, la strada casuale arriva spesso più
vicino alla folla vera, e chi vuole la massima qualità combina le due strade:
un po’ di casualità in un tratto del percorso, nessuna alla fine.

Con la spinta esatta, invece, le due strade portano alla stessa folla, e il
barcollamento obbliga soltanto a fare più passi: se i passi non sono abbastanza
piccoli, la strada casuale arriva un po’ più sparpagliata attorno alla meta,
perché trema fino all'ultimo. È ciò che si vede provando con dati che valgono
soltanto $\pm 1{,}5$.

`````

`````{tab} Superiore

Accanto alla SDE all'indietro esiste un'equazione differenziale ordinaria, e
quindi deterministica, con le stesse marginali a ogni istante. È la **ODE del
flusso di probabilità** (*probability flow ODE*, PF-ODE):

$$
\frac{\mathrm{d}\tilde{\mathbf{x}}(t)}{\mathrm{d}t}
= \mathbf{f}(\tilde{\mathbf{x}}(t),t)
- \tfrac{1}{2}g^2(t)\,\nabla_{\mathbf{x}}\log
p_t(\tilde{\mathbf{x}}(t)) .
$$

Rispetto alla SDE all'indietro le differenze sono soltanto due: il termine di
rumore è scomparso, e il coefficiente del punteggio è dimezzato. La ragione si
trova nell'equazione che governa l'evoluzione della densità, che per la SDE in
avanti è l'equazione di Fokker-Planck,

$$
\partial_t p_t = -\nabla\!\cdot\!\big(\mathbf{f}\,p_t\big)
+ \tfrac12 g^2(t)\,\Delta p_t ,
$$

e poiché $\Delta p_t = \nabla\!\cdot\!\big(p_t\nabla\log p_t\big)$, la si può
riscrivere come

$$
\partial_t p_t = -\nabla\!\cdot\!\Big[\big(\mathbf{f}
- \tfrac12 g^2(t)\,\nabla\log p_t\big)\,p_t\Big] ,
$$

cioè l'equazione di continuità di un flusso deterministico con velocità
$\mathbf{f} - \tfrac12 g^2\nabla\log p_t$. Questo flusso è la PF-ODE, che
quindi ha le stesse marginali del processo in avanti. [Il fattore $\tfrac12$ è
esattamente quanto serve a far rientrare nel trasporto il termine diffusivo che
si è tolto]{.pt-matita}. La stessa riscrittura dà la SDE all'indietro di
Anderson, se si spezza $\tfrac12 g^2\Delta p_t$ in $g^2\Delta p_t - \tfrac12
g^2\Delta p_t$ e si inverte il tempo {cite}`song2021score`.

Da qui discendono tre conseguenze:

- **Invertibilità.** La PF-ODE definisce un flusso deterministico
  $\Phi_{t\to s}$. Se il campo è lipschitziano in $\mathbf{x}$, e quindi la
  soluzione è unica, il flusso è una biiezione fra gli *stati* e trasporta
  $p_{\text{dati}}$ in $p_T$. Su questa proprietà si basa l’*inversione DDIM*,
  che integra la ODE dall'immagine al suo rumore e serve per l'editing e per
  l'interpolazione nello spazio del rumore. Per un campo stimato da una rete la
  condizione vale su $[\delta, T]$ con $\delta > 0$: se la rete predice
  $\boldsymbol{\epsilon}$, il fattore $1/\sigma_t$ cresce senza limite per
  $t \to 0$, e questa è una delle ragioni per cui si integra fino a un $\delta$
  piccolo e non fino a zero. Per il punteggio esatto la condizione può venire
  meno vicino a $t = 0$, dove i dati si concentrano.
- **Verosimiglianza esatta.** Trattando la PF-ODE come un {doc}`flusso
  normalizzante continuo </VerosimiglianzaEsatta/a-che-serve>` si ottiene $\log
  p_0(\mathbf{x}_0) = \log p_T(\mathbf{x}_T) + \int_0^T
  \nabla\!\cdot\!\mathbf{v}_t(\mathbf{x}_t)\,\mathrm{d}t$, con $\mathbf{v}_t$
  il campo di velocità della ODE e la divergenza stimata in modo stocastico
  con lo stimatore di Hutchinson {cite}`hutchinson1989stochastic`, come in
  FFJORD, presentato nella stessa sezione sui flussi continui. È un calcolo
  che la SDE non permette.
- **Errore di discretizzazione.** Su una traiettoria liscia un integratore di
  ordine $p$ accumula un errore $O(h^p)$, dove $h$ è il passo. Le traiettorie
  della SDE, invece, hanno regolarità di Hölder di esponente inferiore a $1/2$,
  e i metodi stocastici si fermano a ordini bassi. È questa la ragione
  strutturale per cui i campionatori a pochi passi lavorano sulla ODE.

La ODE ha però anche uno svantaggio, che la letteratura ha misurato. Con il
punteggio esatto la SDE e la ODE hanno le stesse marginali, e quindi la stessa
qualità e la stessa varietà. Con un punteggio stimato, invece, la SDE dà
spesso campioni migliori: la componente di Langevin che contiene riporta a ogni
passo il campione verso la marginale giusta e corregge in parte gli errori dei
passi precedenti, mentre la ODE li porta con sé fino alla fine
{cite}`karras2022elucidating`.

Questo vantaggio della SDE ha due limiti. Il primo è che la discretizzazione
della parte stocastica introduce a sua volta un errore, e un eccesso di rumore
aggiunto e poi tolto impoverisce i dettagli: per questo Karras e colleghi
attivano la stocasticità soltanto in un intervallo di livelli di rumore, e ne
regolano l'intensità caso per caso. Il secondo limite è che il guadagno si
riduce man mano che il modello migliora: su CIFAR-10, con il loro
addestramento migliore, qualunque quantità di rumore peggiora il risultato,
mentre su ImageNet $64\times64$ il rumore resta utile. Da qui nascono i
campionatori ibridi, che iniettano rumore in un tratto del percorso e seguono
la sola ODE nel resto.

`````

L'equivalenza fra le due strade si verifica in poche righe, senza addestrare
alcuna rete. Se i dati possono valere soltanto $-1{,}5$ o $+1{,}5$, cioè le due
*mode* della distribuzione (i due valori attorno a cui i dati si addensano), il
punteggio esatto si scrive a mano, e la prova riguarda la sola matematica,
senza gli errori di una rete.

```python
def punteggio(x, t):
    """Il punteggio esatto della mistura, senza nessuna rete."""
    a, s = alpha(t), sigma(t)
    d = x[:, None] - a * MODI[None, :]
    w = np.exp(-0.5 * (d / s)**2)
    w /= w.sum(axis=1, keepdims=True)
    return -(w * d).sum(axis=1) / s**2

n_camp, M = 5000, 500
dt = T / M

# la strada deterministica: dal rumore ai dati, senza sorteggiare niente
y = rng.normal(size=n_camp)
for k in range(M):
    t = T - k * dt
    y = y + dt * 0.5 * beta(t) * (y + punteggio(y, t))

# la strada casuale: la stessa cosa con il tremore acceso
z = rng.normal(size=n_camp)
for k in range(M):
    t = T - k * dt
    z = (z + dt * (0.5 * beta(t) * z + beta(t) * punteggio(z, t))
         + np.sqrt(beta(t) * dt) * rng.normal(size=n_camp))

for nome, v in (("ODE", y), ("SDE", z)):
    print(nome, round(float((v < 0).mean()), 4),
          round(float(v[v < 0].mean()), 4), round(float(v[v > 0].mean()), 4),
          round(float(np.abs(np.abs(v) - 1.5).mean()), 4))
# -> ODE 0.501 -1.5003 1.5 0.0055
# -> SDE 0.4998 -1.5001 1.5005 0.0135
```

Le due strade arrivano nello stesso punto: metà dei campioni cade su ciascuna
moda, e le mode si trovano a $\pm 1{,}5$. L'ultima colonna riporta la distanza
media fra un campione e la propria moda, e mostra la differenza fra le due
strade: quella casuale lascia una dispersione due volte e mezzo più larga,
perché continua ad aggiungere rumore fino all'ultimo passo.

Resta da verificare che la strada deterministica si percorra davvero nei due
sensi.

```python
ts = np.linspace(1e-3, T, M + 1)
campo = lambda x, t: -0.5 * beta(t) * (x + punteggio(x, t))

partenza = rng.choice(MODI, size=6) + 0.01 * rng.normal(size=6)
x = partenza.copy()
for k in range(M):                      # dai dati al rumore
    x = x + (ts[k + 1] - ts[k]) * campo(x, ts[k])
rumore = x.copy()
for k in range(M, 0, -1):               # e ritorno, sulla stessa strada
    x = x - (ts[k] - ts[k - 1]) * campo(x, ts[k])

print(np.round(rumore, 3))
# -> [-0.354  2.779  0.572 -0.04   0.562 -0.623]
print(round(float(np.abs(x - partenza).max()), 4))   # -> 0.0077
```

I sei valori di partenza, portati fino al rumore e poi riportati indietro,
tornano dove erano, a meno di otto millesimi. Questo residuo è l'errore dovuto
all'integrazione a passi finiti, e non un difetto della strada: è la
grandezza che i campionatori veloci cercano di ridurre a parità di passi.

## Quattro modi di dire la stessa cosa

Leggendo il codice di più librerie si incontrano reti che predicono
grandezze in apparenza diverse. In realtà predicono la stessa informazione,
scritta in quattro modi: da una qualsiasi delle quattro uscite le altre tre si
ricavano con una conversione algebrica. Ciò che la rete deve imparare resta
quindi lo stesso; la scelta dell'uscita cambia il condizionamento numerico e
il peso che la loss attribuisce ai diversi livelli di rumore.

`````{tab} Elementare

Davanti a un'immagine rovinata si possono porre quattro domande, e chi sa
rispondere a una qualsiasi di esse sa rispondere anche a tutte le altre.

- Qual era il disturbo? È la domanda di DDPM.
- Qual era l'immagine pulita? È la domanda che sembra più naturale.
- In che direzione salire? È il punteggio.
- Con quale velocità muoversi? Se si considera l'immagine rovinata come un
  punto in viaggio fra l'immagine pulita e il rumore, la velocità dice in quale
  direzione e quanto in fretta quel punto si sta spostando. Si ottiene
  combinando le prime due risposte, e una grandezza dello stesso genere è alla
  base del metodo detto *flow matching*.

Le quattro risposte sono forme della stessa informazione perché l'immagine
rovinata è composta da due parti, l'immagine pulita e il disturbo, mescolate in
proporzioni note. Se si conoscono l'immagine rovinata e una delle due parti,
l'altra si ricava per sottrazione.

[La scelta della domanda lascia invariata la matematica e cambia la precisione
dei calcoli]{.pt-matita}. Chiedere il disturbo funziona male quando
dell'immagine non resta quasi più nulla: per ricavare dal disturbo l'immagine
pulita bisogna ingrandire quel poco che ne resta, e con esso ogni errore della
risposta. Chiedere l'immagine pulita funziona male all'estremo opposto, quando
il disturbo è pochissimo: nell'immagine ne resta una traccia minuscola, e per
ricostruire il disturbo dall'immagine pulita indicata dalla rete bisogna
ingrandire quella traccia, insieme agli errori della risposta. La quarta
domanda, quella sulla velocità, nasce per questo motivo: combina le altre due
in modo da restare affidabile a tutti e due gli estremi, e si usa quando il
percorso deve essere ridotto a pochi passi.

`````

`````{tab} Superiore

Poiché $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$,
le quattro parametrizzazioni sono legate da identità esatte:

$$
\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t
- \sigma_t\hat{\boldsymbol{\epsilon}}}{\alpha_t},
\qquad
\mathbf{s}_\theta(\mathbf{x}_t,t)
= -\frac{\hat{\boldsymbol{\epsilon}}}{\sigma_t},
\qquad
\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol{\epsilon}}
- \sigma_t\hat{\mathbf{x}}_0 ,
$$

dove $\hat{\boldsymbol{\epsilon}}$ è la predizione del rumore,
$\hat{\mathbf{x}}_0$ quella del dato pulito, $\mathbf{s}_\theta$ il punteggio e
$\hat{\mathbf{v}}$ la velocità. L'uscita di una rete addestrata a predire una
qualsiasi delle quattro grandezze si converte nelle altre tre senza
riaddestrare la rete, e per questo le librerie espongono un parametro di
configurazione con cui scegliere la parametrizzazione.

[Le quattro parametrizzazioni sono equivalenti dal punto di vista algebrico, ma
non da quello del condizionamento numerico]{.pt-matita}. Per $t\to 0$ si ha
$\sigma_t\to 0$: la conversione
$\hat{\mathbf{x}}_0\mapsto\hat{\boldsymbol{\epsilon}}$ divide per $\sigma_t$
e amplifica l'errore, mentre quella inversa è ben posta. Per $t\to T$ accade
il contrario: poiché $\alpha_t\to 0$, ricostruire $\hat{\mathbf{x}}_0$ da
$\hat{\boldsymbol{\epsilon}}$ significa dividere per una quantità che tende a
zero. La **$\mathbf{v}$-prediction** {cite}`salimans2022progressive`
interpola fra le due predizioni e resta ben condizionata a entrambi gli
estremi. È la parametrizzazione standard nella distillazione e negli schedule
del rumore che portano il rapporto segnale/rumore a zero all'ultimo passo.

Le loss corrispondenti differiscono soltanto per un peso che
dipende da $t$:

$$
\mathcal{L} = \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}
\Big[\,w(t)\,\lVert \hat{\boldsymbol{\epsilon}}(\mathbf{x}_t,t)
- \boldsymbol{\epsilon}\rVert^2\Big] ,
$$

e ogni scelta di parametrizzazione equivale a una scelta di $w(t)$ nella
formulazione sul rumore. Usando il rapporto segnale/rumore fra le potenze,
$\mathrm{SNR}(t) = \alpha_t^2/\sigma_t^2$, il confronto si scrive in una riga:
$\lVert\hat{\mathbf{x}}_0 - \mathbf{x}_0\rVert^2 =
\lVert\hat{\boldsymbol{\epsilon}} -
\boldsymbol{\epsilon}\rVert^2/\mathrm{SNR}(t)$, $\lVert\mathbf{s}_\theta -
\nabla\log p_t(\mathbf{x}_t \mid \mathbf{x}_0)\rVert^2 =
\lVert\hat{\boldsymbol{\epsilon}} - \boldsymbol{\epsilon}\rVert^2/\sigma_t^2$
e, sul percorso VP, $\lVert\hat{\mathbf{v}} - \mathbf{v}\rVert^2 =
\lVert\hat{\boldsymbol{\epsilon}} - \boldsymbol{\epsilon}\rVert^2/\alpha_t^2 =
\big(1 + 1/\mathrm{SNR}(t)\big)\lVert\hat{\boldsymbol{\epsilon}} -
\boldsymbol{\epsilon}\rVert^2$.

La lettura in termini di pesi si deve a Kingma e colleghi. Nel 2021 scrivono il
limite inferiore variazionale in funzione del solo rapporto segnale/rumore
{cite}`kingma2021variational`; più tardi mostrano che l'obiettivo pesato
equivale a un ELBO su dati aumentati con rumore se il peso, misurato rispetto a
quello dell'ELBO, cresce con $t$ {cite}`kingma2023understanding`. Questo peso è
una funzione del logaritmo del rapporto segnale/rumore, e non il $w(t)$ della
loss sul rumore; la loss sul rumore con peso uniforme e schedule coseno non
soddisfa la condizione. Questa prospettiva spiega perché i confronti fra
articoli che dichiaravano obiettivi diversi risultassero poi difficili da
interpretare: a cambiare era il peso, non l'obiettivo.

`````

## In pratica

```python
# la conversione fra le quattro parametrizzazioni, che nessuna libreria
# nasconde ma tutte chiamano in modo diverso
def converti(eps, x_t, t):
    a, s = alpha(t), sigma(t)
    x0 = (x_t - s * eps) / a
    score = -eps / s
    v = a * eps - s * x0
    return x0, score, v

t = 0.5
x_t = alpha(t) * MODI[0] + sigma(t) * 0.3        # un esempio costruito a mano
eps_vero = 0.3
x0, score, v = converti(eps_vero, x_t, t)
print(round(float(x0), 6), round(float(MODI[0]), 6))     # -> -1.5 -1.5
print(round(float(v), 6),
      round(float(alpha(t) * eps_vero - sigma(t) * MODI[0]), 6))
# -> 1.523836 1.523836
```

La prima riga stampata è il controllo decisivo: a partire dal rumore vero e
dall'immagine rovinata si ricostruisce l'immagine pulita, che coincide con
quella di partenza.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Le due procedure per rovinare un'immagine hanno la stessa forma (il valore
  vecchio, più uno spostamento sistematico, più uno scossone estratto a caso)
  e, quando i passi diventano infinitamente corti, si riducono a una sola
  equazione con due funzioni da scegliere: la deriva, che dice verso dove il
  valore è trascinato, e la diffusione, che dice quanto il valore trema.
- Le due famiglie storiche corrispondono a due scelte di queste funzioni: una
  lascia l'immagine ferma e fa esplodere il rumore, l'altra attenua l'immagine
  mentre aggiunge rumore, così che la larghezza resti sempre attorno a uno. La
  seconda mantiene i numeri in una scala comoda senza bisogno di riscalarli.
- La strada del ritorno esiste, ed è la stessa equazione con un termine in
  più: la spinta verso le zone dense. Questa spinta è l'unico elemento ignoto,
  ed è ciò che la rete impara. Andando all'indietro il tremore resta,
  ma si attenua man mano, mentre la mappa delle zone dense si stringe attorno
  ai dati.
- Accanto alla strada casuale ce n'è una deterministica, che negli stessi
  istanti attraversa le stesse nuvole. Si percorre nei due sensi (quindi ogni
  immagine ha il suo rumore, e si può modificare un'immagine esistente),
  permette di dire quanto è probabile un'immagine e richiede meno passi. Il suo
  limite è che non corregge lungo il percorso gli errori della rete: con una
  spinta imperfetta, la strada casuale arriva spesso più vicino alla folla
  vera.
- Le quattro grandezze che una rete può predire (il disturbo, l'immagine
  pulita, la direzione di salita, la velocità) contengono la stessa
  informazione: conoscendone una si ricavano le altre tre. Cambia soltanto
  dove i calcoli restano precisi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il limite $\Delta t\to 0$ dà $\mathrm{d}\mathbf{x} =
  \mathbf{f}(\mathbf{x},t)\mathrm{d}t + g(t)\mathrm{d}\mathbf{w}$. Con deriva
  lineare il nucleo è gaussiano in forma chiusa,
  $p_t(\mathbf{x}_t\mid\mathbf{x}_0)=\mathcal{N}(\alpha_t\mathbf{x}_0,
  \sigma_t^2\mathbf{I})$, e il campionamento di $\mathbf{x}_t$ è
  *simulation-free*.
- VE: $\mathbf{f}=\mathbf{0}$, $g=\sqrt{\mathrm{d}\sigma^2/\mathrm{d}t}$.
  VP: $\mathbf{f}=-\tfrac12\beta\mathbf{x}$, $g=\sqrt{\beta}$, con
  $\alpha_t^2+\sigma_t^2=1$. Le due differiscono per come fanno scendere il
  rapporto segnale/rumore e per il riscalamento.
- Anderson (1982): $\mathrm{d}\bar{\mathbf{x}} = [\mathbf{f} -
  g^2\nabla\log p_t]\mathrm{d}t + g\,\mathrm{d}\bar{\mathbf{w}}$, con marginali
  identiche a quelle del processo in avanti se parte da $p_T$. Il punteggio è
  l'unico termine ignoto; con $\mathbf{f}=\mathbf{0}$ l'equazione somiglia a
  una dinamica di Langevin verso un bersaglio che si stringe, con deriva
  doppia e un orologio $\tau(s)=\tfrac12 g^2(T-s)$ che non è una temperatura.
- PF-ODE: $\dot{\tilde{\mathbf{x}}} = \mathbf{f} -
  \tfrac12 g^2\nabla\log p_t$, stesse marginali, traiettorie deterministiche.
  Dà invertibilità (con un campo lipschitziano), verosimiglianza esatta con
  lo stimatore di Hutchinson e traiettorie lisce (quindi integratori di ordine
  alto). Con un punteggio stimato la SDE dà spesso campioni migliori, perché la
  stocasticità corregge in parte gli errori dei passi precedenti; il vantaggio
  si riduce al migliorare del modello.
- Le quattro parametrizzazioni sono legate da
  $\hat{\mathbf{x}}_0 = (\mathbf{x}_t-\sigma_t\hat{\boldsymbol{\epsilon}})/
  \alpha_t$, $\mathbf{s}=-\hat{\boldsymbol{\epsilon}}/\sigma_t$,
  $\hat{\mathbf{v}}=\alpha_t\hat{\boldsymbol{\epsilon}}-\sigma_t
  \hat{\mathbf{x}}_0$, e differiscono solo per il peso $w(t)$ nella loss. La
  $\mathbf{v}$-prediction è ben condizionata a entrambi gli estremi, dove le
  altre due degenerano.
```
`````

Nel tempo continuo la diffusione acquista una struttura precisa: si sceglie
come rovinare i dati, il ritorno è determinato di conseguenza, e l'unica cosa
da imparare è una funzione, il punteggio.

Questa struttura lascia però aperta una domanda. Il percorso è stato costruito
rovinando i dati con rumore gaussiano, in proporzioni che cambiano istante per
istante, e questa scelta fissa la forma delle traiettorie della ODE, che in
generale sono curve: per seguire una curva servono molti passi. Esiste un modo
di scegliere il percorso invece di ereditarlo, e magari di sceglierlo
rettilineo?
