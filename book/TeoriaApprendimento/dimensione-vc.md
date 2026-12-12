---
titolo_ricerca: "Dimensione VC: garanzie con infinite ipotesi"
descrizione: "Come si dà una garanzia quando le ipotesi sono infinite: la
  dimensione VC, il concetto di frantumare un insieme di punti e il legame con
  il caso peggiore."
---
# Quando le ipotesi sono infinite: la dimensione VC

Le soglie su un segmento sono infinite, eppure l'esperimento delle
{doc}`mille soglie <pac>` indicava che cento esempi bastano comunque. Serve
allora un conteggio diverso, in cui al posto delle regole si contano le
**dicotomie** (*dichotomies*), cioè i modi diversi in cui le regole dividono un
insieme di punti fra le due classi. Se a ciascuna classe si assegna un colore,
ogni dicotomia è una colorazione dei punti. Con questo conteggio, due soglie
che mettono gli stessi esempi dalla stessa parte sono, per quegli esempi, la
stessa regola.

Su questo conteggio si basa una misura che porta le iniziali di Vapnik e
Chervonenkis {cite}`vapnik1971uniform`, la dimensione VC; la storia dei due è
raccontata nella {doc}`sezione sulle SVM </MachineLearning/svm>`. Quando una
famiglia di regole riesce a dividere un insieme di punti fra le due classi in
tutti i modi possibili, si dice che lo *frantuma* (*shatter*). La
**dimensione VC** (*VC dimension*) di una famiglia è il numero massimo di punti
che riesce a frantumare, se li si dispone nel modo più favorevole.

```{figure} ../figures/frammentare.svg
:name: fig-frammentare
:alt: "In alto otto riquadri, uno per ciascuna colorazione di tre punti disposti a triangolo: in ognuno una retta tratteggiata separa i due colori, o lascia tutti i punti dalla stessa parte quando il colore è uno solo. In basso due riquadri con quattro punti ciascuno, in cui nessuna retta separa i colori: nel primo i quattro punti stanno ai vertici di un quadrilatero e hanno lo stesso colore a due a due sulle diagonali; nel secondo un punto sta dentro il triangolo formato dagli altri tre e ha un colore diverso dal loro."
:width: 100%

Una retta divide tre punti non allineati in tutti gli otto modi possibili, e
per questo si dice che li frantuma. Quattro punti, invece, non sono mai
frantumati: comunque siano disposti, esiste una colorazione che nessuna retta
separa. Se i punti stanno ai vertici di un quadrilatero, i due punti di una
diagonale hanno un colore e quelli dell'altra l'altro. Se uno sta dentro il
triangolo formato dagli altri tre, quel punto ha un colore e gli altri tre
l'altro. Se sono allineati, i colori si alternano.
```

## Frantumare un insieme di punti

`````{tab} Elementare

Su un foglio metti alcuni puntini, nei posti che scegli tu. Poi un avversario
li colora di rosso e di blu come preferisce, e tu devi posare un righello in
modo che i rossi stiano tutti da una parte e i blu tutti dall'altra. Chi vince?

Con tre puntini non allineati vinci sempre ({numref}`fig-frammentare`). Le
colorazioni possibili sono otto (due colori per ciascuno dei tre puntini,
$2\cdot2\cdot2$), e sono di due tipi. Se i tre puntini hanno tutti lo stesso
colore, posi il righello lontano da loro; se uno ha un colore diverso dagli
altri due, posi il righello fra quel puntino e gli altri due. Quando però i tre
puntini stanno in fila, perdi: la colorazione rosso, blu, rosso non si separa
con un righello. Per questo, nel gioco, i posti li scegli tu: conta la
disposizione più favorevole.

Quando il righello, per ogni colorazione di un gruppo di puntini, trova una
posizione che separa i rossi dai blu, si dice che **frantuma** quel gruppo. Il
nome viene da qui: prese tutte insieme, le sue posizioni spezzano il gruppo in
tutti i modi possibili.

Con quattro puntini, invece, l'avversario ha sempre una colorazione vincente,
comunque tu li abbia disposti. Se stanno ai vertici di un quadrilatero, dà un
colore ai due puntini di una diagonale e l'altro colore ai due dell'altra, e
nessun righello li separa. Se uno sta dentro il triangolo formato dagli altri
tre, colora quello interno di un colore e gli altri tre dell'altro. Se sono
allineati, alterna i colori, come con tre puntini in fila. Il numero più grande
di puntini che il righello frantuma è quindi tre, e questa è la sua dimensione
VC.

Altri strumenti hanno una dimensione VC diversa. Un paletto piantato su una
strada, blu a sinistra e rosso a destra, è una delle mille soglie, con la
strada al posto del segmento. Il paletto frantuma un punto solo, perché con
due punti non riesce a ottenere la colorazione «rosso a sinistra, blu a
destra». Un tratto di strada dipinto di rosso, con il resto della strada blu,
frantuma due punti ma non tre: con un tratto solo non si ottiene la
colorazione rosso, blu, rosso.

In una stanza le direzioni sono tre, e al posto del righello si usa un foglio di
cartone rigido, che frantuma quattro punti. In uno spazio con dieci direzioni,
l'oggetto che fa le veci del righello ne frantuma undici. I punti sono sempre
uno in più delle direzioni, come sul foglio con i puntini, dove le direzioni
sono due e i punti tre.

Si potrebbe pensare che la dimensione VC conti le manopole di uno strumento,
cioè i suoi parametri. Il righello sul foglio, in effetti, ne ha tre (dove
passa, quanto è inclinato, da che parte sta il rosso) e frantuma tre punti. In
generale, però, non è così: [una curva a onda con un parametro solo, quanto è
fitta, frantuma quanti punti si vuole]{.pt-matita}. I punti vanno messi nei
posti giusti, a distanze che si dimezzano da un punto al successivo. Con i
punti disposti così si dimostra che, qualunque sia la colorazione, si può
scegliere quanto rendere fitta l'onda in modo che passi sopra tutti i rossi e
sotto tutti i blu.

`````

`````{tab} Superiore

Siano $S=(x_1,\dots,x_m)$ un campione di punti e
$\mathcal{H}\subseteq\{-1,+1\}^{\mathcal{X}}$ una famiglia di ipotesi.
Indichiamo con $\mathcal{H}_{|S}=\{(h(x_1),\dots,h(x_m)) : h\in\mathcal{H}\}$
l'insieme delle *dicotomie* che $\mathcal{H}$ realizza su $S$, e con

$$
\Pi_{\mathcal{H}}(m) =
\max_{S\subseteq\mathcal{X},\,|S|=m} \big|\mathcal{H}_{|S}\big|
$$

la **funzione di crescita** (*growth function*). Diciamo che $\mathcal{H}$
*frantuma* $S$ se $|\mathcal{H}_{|S}|=2^m$, cioè se realizza su di esso tutte
le dicotomie possibili, e definiamo la dimensione VC come

$$
\mathrm{VCdim}(\mathcal{H}) = \max\{m : \Pi_{\mathcal{H}}(m) = 2^m\},
$$

con la convenzione che sia infinita se il massimo non esiste.

Per dimostrare che $\mathrm{VCdim}(\mathcal{H})=d$ occorre quindi esibire un
insieme di $d$ punti frantumato e mostrare che *nessun* insieme di $d+1$ punti
è frantumato. Consideriamo gli esempi standard {cite}`mohri2018foundations`.
Le soglie sulla retta orientate in un verso solo hanno dimensione $1$ (se si
ammettono entrambi i versi, $2$). Gli intervalli hanno dimensione $2$, perché
su tre punti la dicotomia $(+,-,+)$ non si realizza (esempio 3.11). I semipiani
di $\mathbb{R}^2$ hanno dimensione $3$. Per quattro punti i casi sono quelli
della figura, a seconda che l'inviluppo convesso abbia quattro o tre vertici.
Se ne ha due, i punti sono allineati, e nessun semipiano separa i due punti
interni da quelli agli estremi (esempio 3.12).

In generale, gli iperpiani di $\mathbb{R}^n$ con termine noto hanno dimensione
$n+1$ (senza termine noto, $n$). Il limite inferiore si ottiene dall'insieme
formato dall'origine e dagli $n$ vettori della base canonica, che gli iperpiani
frantumano: per le etichette $y_0,\dots,y_n\in\{\pm1\}$ bastano
$\mathbf{w}=(y_1,\dots,y_n)$ e $b=y_0/2$. Il limite superiore segue dal
teorema di Radon, secondo cui $n+2$ punti di $\mathbb{R}^n$ si possono sempre
ripartire in due sottoinsiemi i cui inviluppi convessi si intersecano. Nessun
iperpiano separa due insiemi di questo tipo (teorema 3.13).

Per gli iperpiani la dimensione coincide con il numero di parametri liberi, ma
questa coincidenza non è una legge generale. La famiglia
$\{x\mapsto\mathrm{sgn}\sin(\omega x):\omega\in\mathbb{R}\}$, ad esempio, ha
un solo parametro e dimensione VC infinita (esempio 3.16 ed esercizio 3.20).
Per ogni $m$, infatti, i punti $x_i=2^{-i}$ sono frantumati: per le etichette
$y_i\in\{\pm1\}$ basta scegliere
$\omega=\pi\big(1+\sum_{i=1}^{m}2^{i}(1-y_i)/2\big)$. In altri termini,
[la dimensione VC misura le dicotomie che la famiglia *produce* sui dati, non
il modo in cui è scritta]{.pt-matita}.

`````

## Dal caso peggiore a un polinomio

La dimensione VC serve perché fissa un tetto al numero di dicotomie, e questo
tetto cambia natura al crescere dei punti: [fino alla dimensione VC le
dicotomie raddoppiano a ogni punto aggiunto, mentre oltre crescono soltanto
come una potenza fissa del numero dei punti]{.pt-matita}. Questo risultato, su
cui si fonda l'utilità della teoria, prende il nome di **lemma di Sauer** (un
lemma è un teorema che serve a dimostrarne altri).

Ad esempio, le soglie frantumano un punto solo, e per loro la potenza è di
primo grado: su cento esempi le dicotomie sono centouno invece di $2^{100}$.
Davanti a quei cento esempi, infinite soglie valgono quanto una famiglia di
centouno regole.

`````{tab} Elementare

Dieci puntini sul foglio, senza tre allineati, si possono colorare in
$2^{10}=1024$ modi. Quante di queste colorazioni riesce a ottenere un righello?
Contate una per una, sono $92$, meno di una su dieci: un numero vicino a
cento, il quadrato di dieci. Con venti puntini le colorazioni possibili sono
più di un milione, e il righello ne ottiene $382$, vicino a quattrocento, il
quadrato di venti. In altre parole, le colorazioni che il righello ottiene
crescono come il quadrato del numero dei puntini, mentre quelle possibili
raddoppiano a ogni puntino aggiunto.

Grazie a questo conteggio il ragionamento dell'investigatore torna valido.
Ogni posizione del righello è un sospettato, e i puntini colorati sono gli
indizi. Le posizioni possibili sono infinite, ma davanti a venti indizi due
posizioni che li colorano allo stesso modo sono, per quanto riguarda quegli
indizi, lo stesso sospettato. I sospettati davvero diversi, quindi, sono
soltanto poche centinaia.

I sospettati diversi crescono lentamente: quando gli indizi raddoppiano, si
moltiplicano per quattro. Trenta indizi in più, d'altra parte, corrispondono a
poco più di due dimezzamenti e dividono per più di quattro la probabilità che
un sospettato da scartare resti in lista. Raddoppiare gli indizi vuol dire
aggiungerne tanti quanti ce ne sono già, quindi, non appena gli indizi sono una
trentina, il raddoppio divide quella probabilità per più di quattro, e poi per
un numero sempre più grande. Per questo, alla lunga, i dimezzamenti prevalgono
sulla crescita dei sospettati.

Per calcolare il tetto non serve nemmeno sapere com'è fatto lo strumento: basta
conoscere la sua dimensione VC. Se uno strumento frantuma al più tre punti, le
colorazioni che ottiene su dieci punti non superano $1+10+45+120=176$, cioè il
numero dei modi di scegliere nessuno, uno, due o tre punti fra dieci. I numeri
$45$ e $120$ sono quelli già ottenuti nella sezione su
{doc}`contare i casi </Matematica/probabilita-statistica>`.

Il tetto ha questa forma perché a colorazioni diverse corrispondono gruppetti
diversi di punti, ciascuno frantumato dallo strumento, e un gruppetto
frantumato ha al più tre punti. Le colorazioni, perciò, non possono superare il
numero dei modi di scegliere al più tre punti.

Nel caso del paletto la corrispondenza si vede subito. Con quattro puntini
sulla strada, le colorazioni che il paletto ottiene sono cinque: tutti rossi,
oppure blu fino al primo, al secondo, al terzo o al quarto. Anche i gruppetti
che il paletto frantuma sono cinque: il gruppetto vuoto e i quattro gruppetti
di un solo puntino. A «tutti rossi» corrisponde il gruppetto vuoto, a «blu fino
al secondo» il secondo puntino, e così via. Tornando al righello, le $92$
colorazioni contate una per una stanno sotto il tetto, come deve essere.

Ne segue una regola pratica: gli esempi necessari crescono con la dimensione
VC, così come, con una lista finita, crescevano con il numero di raddoppi dei
sospettati. Uno strumento più potente, cioè con una dimensione VC più grande,
sbaglia meno sugli esempi che ha visto, ma ne richiede di più prima che ci si
possa fidare di ciò che ha imparato. Chi sceglie lo strumento sceglie anche un
compromesso fra questi due aspetti.

Esiste anche un minimo che non si può aggirare: nessun metodo, per quanto
astuto, riesce a imparare in tutti i casi con meno esempi di una quantità
proporzionale alla dimensione VC. Quando poi la dimensione VC è infinita, come
per l'onda, nessun numero di esempi basta in tutti i casi. Uno strumento così
riesce a ottenere qualunque colorazione, e quindi dai colori che ha visto non
impara niente.

`````

`````{tab} Superiore

**Lemma di Sauer** (dimostrato da Vapnik e Chervonenkis in una forma diversa,
poi da Sauer e da Shelah indipendentemente
{cite}`sauer1972density,shelah1972combinatorial`; Mohri e colleghi, teorema
3.17 e corollario 3.18). Se $\mathrm{VCdim}(\mathcal{H})=d$, per ogni $m$ vale

$$
\Pi_{\mathcal{H}}(m) \le \sum_{i=0}^{d}\binom{m}{i}
\qquad\text{e, per } m\ge d,\qquad
\Pi_{\mathcal{H}}(m) \le \Big(\frac{em}{d}\Big)^{d} = O(m^d).
$$

La dimostrazione più breve si basa sul lemma di Pajor. Per ogni insieme $S$ di
$m$ punti, le dicotomie che $\mathcal{H}$ realizza su $S$ non sono più numerose
dei sottoinsiemi di $S$ che $\mathcal{H}$ frantuma,
$|\mathcal{H}_{|S}|\le|\{T\subseteq S:\ \mathcal{H}\text{ frantuma }T\}|$. Il
lemma di Pajor si dimostra per induzione su $m$, togliendo un punto alla volta.
Poiché un sottoinsieme frantumato ha al più $d$ elementi, i sottoinsiemi
frantumati sono al più $\sum_{i\le d}\binom{m}{i}$. La forma chiusa, per
$m\ge d$, segue
dalla catena $\sum_{i\le d}\binom{m}{i}\le\sum_{i\le d}\binom{m}{i}(m/d)^{d-i}
\le(m/d)^d(1+d/m)^m\le(em/d)^d$.

La funzione di crescita, quindi, o è uguale a $2^m$ per ogni $m$ (dimensione
infinita) oppure è maggiorata da un polinomio di grado $d$: non esistono casi
intermedi. In particolare, per i semipiani del piano il teorema di Cover sulle
dicotomie lineari {cite}`cover1965geometrical` fornisce il valore esatto per
punti in posizione generale, $\Pi(m)=m^2-m+2$, che resta sotto il tetto di
Sauer $\sum_{i\le 3}\binom{m}{i}$.

Il **limite VC** (*VC bound*; Mohri e colleghi, corollario 3.19) afferma che,
con probabilità almeno $1-\delta$, per ogni $h\in\mathcal{H}$ vale

$$
R(h) \le \hat{R}_S(h) + \sqrt{\frac{2d\log\frac{em}{d}}{m}}
+ \sqrt{\frac{\log\frac{1}{\delta}}{2m}} .
$$

Il limite si ottiene sostituendo $\Pi_{\mathcal{H}}$ a $|\mathcal{H}|$ nella
disuguaglianza dell'unione, ma la sostituzione non è immediata, perché $R(h)$
dipende dall'intera distribuzione e non soltanto dalle dicotomie su $S$.
Vapnik e Chervonenkis la rendono possibile con la *simmetrizzazione*. Si
rimpiazza $R(h)$ con il rischio empirico su un secondo campione, detto
fantasma, si riconduce il problema alle dicotomie sui $2m$ punti dei due
campioni e si applica la disuguaglianza dell'unione a $\Pi_{\mathcal{H}}(2m)$.
Lo scarto che ne risulta è
$\sqrt{(8d\log\frac{2em}{d}+8\log\frac{4}{\delta})/m}$.

Le costanti più strette del corollario 3.19 si ottengono per un'altra via: il
lemma di Massart, che è lo strumento della complessità di Rademacher, applicato
alla funzione di crescita. Il tasso, però, resta lo stesso,
$O\big(\sqrt{d\log(m/d)/m}\big)$. Nel caso realizzabile, come per le famiglie
finite, migliora a $O\big(d\log(m/d)/m\big)$ {cite}`blumer1989learnability`.

Il teorema fondamentale della teoria PAC, dimostrato da Blumer, Ehrenfeucht,
Haussler e Warmuth {cite}`blumer1989learnability`, afferma che una classe è
PAC-apprendibile in modo indipendente dalla distribuzione se e solo se la sua
dimensione VC è finita. Il limite, inoltre, è ottimo a meno del fattore
logaritmico: nel caso agnostico nessun algoritmo può garantire, per ogni
distribuzione e con confidenza superiore a $63/64$, uno scarto $\varepsilon$
dalla migliore ipotesi di $\mathcal{H}$ usando meno di $d/(320\,\varepsilon^2)$
esempi (Mohri e colleghi, teorema 3.23, per $d>1$). La costante è piccola e il
limite superiore è largo, ma in entrambi i versi la dipendenza da $d$ è quella
giusta.

Resta un compromesso: una famiglia con $d$ più grande abbassa $\hat{R}_S$, ma
alza il termine di complessità. È lo stesso contrasto fra errore di
approssimazione ed errore di stima visto a proposito dello {doc}`spazio delle
ipotesi </MachineLearning/apprendimento-supervisionato>`, questa volta misurato
da un numero. Vapnik lo ha affrontato con la **minimizzazione del rischio
strutturale** (*structural risk minimization*), che sceglie la famiglia in cui
la somma dei due termini è minima.

`````

Il programma conta le dicotomie che una retta produce su punti estratti a caso.
Le rette sono infinite, ma basta provare quelle che passano per due dei punti,
spostate di pochissimo, perché ogni dicotomia che una retta realizza si ottiene
da una di queste. Poi confronta il conteggio con il tetto di Sauer e con la
formula esatta che Thomas Cover ha dato per le rette nel 1965: $m$ punti senza
tre allineati ammettono $m^2-m+2$ dicotomie. Infine calcola, per le rette del
piano e per un numero crescente di esempi, di quanto al massimo l'errore vero
può superare l'errore sugli esempi secondo la garanzia della dimensione VC.

```python
import numpy as np
from itertools import combinations
from math import comb, e, log, sqrt

rng = np.random.default_rng(1)

def colorazioni_di_rette(punti):
    """Le colorazioni che una retta produce sui punti, cercate tutte.
    Ogni colorazione realizzabile si ottiene, spostando appena la retta, da
    una retta che passa per due dei punti: si decide poi da che parte stanno
    quei due con una rotazione o una traslazione minuscola."""
    m = len(punti)
    trovate = {tuple([1] * m), tuple([0] * m)}
    for i, j in combinations(range(m), 2):
        d = punti[j] - punti[i]
        lato = np.sign((punti - punti[i]) @ np.array([-d[1], d[0]]))
        for a in (1, -1):
            for b in (1, -1):
                y = lato.copy()
                y[i], y[j] = a, b
                for verso in (1, -1):                    # e la retta capovolta
                    trovate.add(tuple(int(v > 0) for v in verso * y))
    return trovate

for m in (3, 4, 5, 10, 20):
    n = len(colorazioni_di_rette(rng.random((m, 2))))
    sauer = sum(comb(m, i) for i in range(4))           # dimensione VC d = 3
    print(f"m={m:>2}: tutte {2**m:>7}, con una retta {n:>3}"
          f" (m^2-m+2 = {m * m - m + 2}), tetto di Sauer {sauer:>4}")

# il bound di Mohri, corollario 3.19, per le rette del piano (d = 3), delta = 0,01
d, delta = 3, 0.01
for m in (100, 1_000, 10_000, 100_000):
    scarto = sqrt(2 * d * log(e * m / d) / m) + sqrt(log(1 / delta) / (2 * m))
    print(f"m={m:>6}: rischio vero al massimo rischio empirico + {scarto:.3f}")
```

```text
m= 3: tutte       8, con una retta   8 (m^2-m+2 = 8), tetto di Sauer    8
m= 4: tutte      16, con una retta  14 (m^2-m+2 = 14), tetto di Sauer   15
m= 5: tutte      32, con una retta  22 (m^2-m+2 = 22), tetto di Sauer   26
m=10: tutte    1024, con una retta  92 (m^2-m+2 = 92), tetto di Sauer  176
m=20: tutte 1048576, con una retta 382 (m^2-m+2 = 382), tetto di Sauer 1351
m=   100: rischio vero al massimo rischio empirico + 0.672
m=  1000: rischio vero al massimo rischio empirico + 0.250
m= 10000: rischio vero al massimo rischio empirico + 0.089
m=100000: rischio vero al massimo rischio empirico + 0.031
```

Le prime righe dell'uscita illustrano il lemma di Sauer. Mentre le dicotomie
possibili raddoppiano a ogni punto, quelle ottenute con una retta crescono come
il quadrato del numero dei punti e restano sotto il tetto. Il conteggio fatto
provando le rette coincide anche, riga per riga, con la formula di Cover.

Le ultime righe mostrano che cosa promette la garanzia. Come tutte le garanzie
della teoria, afferma che l'errore vero non supera l'errore sugli esempi più
uno scarto, che cresce con la dimensione VC e diminuisce con il numero degli
esempi. Con cento esempi lo scarto promesso è $0{,}67$, cioè sessantasette
punti percentuali, e la garanzia non dice quasi niente. Con mille esempi lo
scarto è un quarto, e per scendere a tre punti percentuali ne servono
centomila. Sono valori larghi perché la garanzia vale per qualunque
distribuzione, e quindi anche per la peggiore, mentre quella dei dati reali di
solito non lo è.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una famiglia infinita di regole, davanti a un numero finito di esempi, si
  comporta come una famiglia finita, perché contano soltanto le colorazioni
  diverse che produce su quegli esempi.
- La dimensione VC è il numero più grande di punti che la famiglia riesce a
  colorare in tutti i modi, quando i punti sono disposti nel modo più
  favorevole: tre per un righello sul foglio, uno per un paletto su una strada.
  Non è il numero dei parametri: un'onda con un parametro solo ha dimensione
  VC infinita.
- Oltre la dimensione VC le colorazioni crescono lentamente, e gli esempi
  necessari crescono insieme a lei; se è infinita, nessun numero di esempi
  basta in tutti i casi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- $\mathrm{VCdim}(\mathcal{H})$ è il massimo $m$ con $\Pi_{\mathcal{H}}(m)=2^m$.
  Gli iperpiani in $\mathbb{R}^n$ hanno dimensione $n+1$ (il limite inferiore
  viene dall'origine con la base canonica, quello superiore dal teorema di
  Radon). La famiglia $\mathrm{sgn}\sin(\omega x)$ ha dimensione infinita con
  un solo parametro.
- Lemma di Sauer: $\Pi_{\mathcal{H}}(m)\le\sum_{i\le d}\binom{m}{i}\le(em/d)^d$.
  Limite VC:
  $R(h)\le\hat{R}_S(h)+\sqrt{2d\log(em/d)/m}+\sqrt{\log(1/\delta)/(2m)}$.
- Una classe è PAC-apprendibile, in modo indipendente dalla distribuzione, se e
  solo se $d<\infty$ (Blumer e colleghi, 1989); nel caso agnostico vale il
  limite inferiore $m=\Omega(d/\varepsilon^2)$.
```
`````

La garanzia della dimensione VC ha un difetto, che i numeri calcolati per le
rette lasciano intuire: considera la peggiore distribuzione possibile e i
peggiori punti possibili, e non si accorge che un campione reale può essere
molto più favorevole. Ad esempio, una retta che separa due nuvole di punti
lontane, lasciando fra loro una strada larga, e una retta che passa rasente ai
punti appartengono alla stessa famiglia, con la stessa dimensione VC. La
garanzia tratta le due rette allo stesso modo.
