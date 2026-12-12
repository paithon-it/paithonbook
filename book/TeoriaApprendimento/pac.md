---
titolo_ricerca: "Apprendimento PAC: probabilmente corretto"
descrizione: "Che cos'è l'apprendimento PAC: la definizione di Valiant con
  tolleranza e confidenza, e come si ottengono garanzie contando le ipotesi di
  famiglie finite."
---
# Probabilmente, approssimativamente corretto

La definizione di Valiant, nella forma in cui oggi la si enuncia, dipende da due
parametri. Il primo è la tolleranza $\varepsilon$, l'errore massimo che si
accetta nel modello finale. Il secondo è la **confidenza** (*confidence*)
$1-\delta$, e riguarda il campione di esempi, che è estratto a caso. Fra tutti
i campioni possibili si accetta che una frazione $\delta$, quella dei più
sfortunati, produca un modello con un errore superiore alla tolleranza; su
tutti gli altri l'errore non deve superarla.

Fissati i due parametri, resta da stabilire quanti esempi servono. In
particolare interessa come cresce il loro numero $m$ quando le due richieste
diventano più severe (una tolleranza più piccola, una confidenza più alta) e
quando si allarga lo {doc}`spazio delle ipotesi
</MachineLearning/apprendimento-supervisionato>` $\mathcal{H}$ fra cui si
sceglie. Partiamo dal caso più semplice: una famiglia finita di regole, che
contiene di sicuro la regola giusta.

## Famiglie finite: contare le ipotesi

`````{tab} Elementare

Un investigatore ha una lista di mille sospettati, e sa per certo che il
colpevole è fra loro. I sospettati sono le regole candidate, il colpevole è la
regola giusta e gli indizi sono gli esempi. Gli indizi arrivano uno alla volta,
a caso, e ciascuno scagiona i sospettati che lo contraddicono: un'impronta di
scarpa numero quarantadue, ad esempio, esclude chi porta il trentotto. Dopo un
certo numero di indizi restano in lista soltanto i sospettati compatibili con
tutti, e l'investigatore ne indica uno qualunque.

All'investigatore non serve il colpevole in persona: gli basta un sospettato
che si comporti quasi sempre come lui, cioè che contraddica meno del cinque per
cento di tutti gli indizi che potrebbero arrivare. Questa è la prima
richiesta, la tolleranza.

Un sospettato che contraddice più del cinque per cento degli indizi va
scartato, e ogni indizio ha almeno cinque probabilità su cento di scagionarlo:
lo lascia in lista, al più, novantacinque volte su cento. Per restare in lista
dopo due indizi il sospettato deve superarli tutti e due, quindi le
probabilità si moltiplicano: al più $0{,}95 \cdot 0{,}95 \approx 0{,}90$. Dopo
quattordici indizi la probabilità scende sotto la metà, perché $0{,}95$
moltiplicato per sé stesso quattordici volte fa circa $0{,}49$, e poi si
dimezza ancora ogni quattordici indizi in più.

I sospettati da scartare, però, possono essere molti, fino a
novecentonovantanove, e se anche uno solo di loro resta in lista
l'investigatore potrebbe indicare lui. In questo caso le probabilità non si
moltiplicano più, ma si sommano. Si moltiplicavano quando lo stesso sospettato
doveva superare il primo indizio e poi il secondo. Ora basta che arrivi in
fondo uno qualunque dei sospettati da scartare, e la probabilità che succeda
non supera la somma delle probabilità di ciascuno. Allo stesso modo, in una
lotteria da mille biglietti la probabilità che almeno un biglietto vinca non
supera la somma delle probabilità dei singoli biglietti. Ma mille probabilità
piccole, sommate, fanno una probabilità grande.

L'investigatore vuole che succeda al massimo una volta su cento che anche un
solo sospettato da scartare arrivi in fondo. Quella volta su cento è la
probabilità di fallire, e si indica con $\delta$; le novantanove volte su cento
in cui l'investigatore riesce sono la confidenza, la seconda richiesta.
Tolleranza e probabilità di fallire sono la coppia già incontrata nel banco di
prova della {doc}`sezione sulla concentrazione </Matematica/concentrazione>`,
dove si accettava di mancare il bersaglio una volta su venti.

Allora la somma delle mille probabilità deve restare sotto uno su cento, e ci
resta se ciascuna è sotto uno su centomila: mille volte uno su centomila fa uno
su cento. Per portare una probabilità da uno a uno su cento servono quasi sette
dimezzamenti ($2^7=128$), e per dividerla ancora per mille ne servono altri
dieci ($2^{10}=1024$). In tutto sono diciassette dimezzamenti, che a
quattordici indizi ciascuno fanno $238$ indizi. Il calcolo fatto senza
arrotondare dà $225$, perché in realtà i dimezzamenti sono un po’ meno di
diciassette e ciascuno richiede un po’ meno di quattordici indizi.

[Se i sospettati raddoppiano, servono soltanto altri quattordici
indizi]{.pt-matita}, perché, per tenere la somma sotto uno su cento, la
probabilità di ciascuno va dimezzata una volta in più. Per questo, con un
milione di sospettati invece di mille, cioè con circa dieci raddoppi in più,
ne servono $360$, e non duecentoventicinquemila, come accadrebbe se gli indizi
crescessero in proporzione ai sospettati.

Stringere la tolleranza, al contrario, moltiplica il numero di indizi. Se il
sospettato indicato deve contraddire meno dell'uno per cento degli indizi,
anziché del cinque per cento, ogni indizio scagiona un sospettato da scartare
cinque volte più di rado, e quindi gli indizi necessari diventano cinque volte
tanti.

Questo calcolo è prudente: può chiedere più indizi di quanti ne servano
davvero. Somma infatti le probabilità che ciascuno dei mille sospettati resti
in lista, come se due di loro non potessero mai restarci insieme. Due
sospettati quasi identici, come due gemelli, vengono invece scagionati quasi
sempre dagli stessi indizi: se resta in lista l'uno, di solito resta anche
l'altro.

Il ragionamento dell'investigatore vale a certe condizioni. La prima è che il
colpevole sia nella lista. Se non c'è, nessun sospettato è compatibile con
tutti gli indizi, e bisogna scegliere quello che ne contraddice di meno. In
questo caso, per distinguere chi sbaglia il cinque per cento da chi sbaglia il
sei servono centinaia di migliaia di indizi, invece di centinaia. Lo stesso
vale per un sondaggio, che per una precisione di un punto percentuale ha
bisogno di molti più intervistati che per una precisione di cinque punti.

La ragione è spiegata nella {doc}`sezione sulla legge dei grandi numeri
</Matematica/probabilita-statistica>`: l'incertezza di una percentuale stimata
contando cala soltanto come uno diviso la radice del numero dei dati. Per
dimezzare l'incertezza, quindi, non basta raddoppiare gli indizi: ne servono
quattro volte tanti.

La seconda condizione è che gli indizi provengano tutti dalla stessa scena del
crimine. La terza è che i sospettati siano in numero finito, perché con
infiniti sospettati la somma avrebbe infiniti termini e non darebbe più nessuna
garanzia; per quel caso serve un altro modo di contare, quello della
{doc}`sezione sulla dimensione VC </TeoriaApprendimento/dimensione-vc>`.
Infine, mille sospettati si possono controllare uno per uno, ma una lista di un
miliardo di miliardi non si riesce a scorrere, nemmeno quando gli indizi
basterebbero.

`````

`````{tab} Superiore

**Definizione** (Valiant {cite}`valiant1984theory`, nella forma di Mohri e
colleghi {cite}`mohri2018foundations`). Una classe di concetti $\mathcal{C}$ è
**PAC-apprendibile** (*PAC-learnable*) se esistono un algoritmo $\mathcal{A}$
e un polinomio $\mathrm{poly}(\cdot,\cdot,\cdot,\cdot)$ tali che, per ogni
$\varepsilon>0$ e $\delta>0$, per ogni distribuzione $\mathcal{D}$ su
$\mathcal{X}$ e per ogni concetto bersaglio $c\in\mathcal{C}$, l'ipotesi $h_S$
restituita da $\mathcal{A}$ su un campione di dimensione
$m\ge\mathrm{poly}\big(1/\varepsilon,1/\delta,n,\mathrm{size}(c)\big)$ soddisfa

$$
\Pr_{S\sim\mathcal{D}^m}\big[R(h_S)\le\varepsilon\big]\ge 1-\delta ,
$$

dove $n$ misura la dimensione di un esempio e $\mathrm{size}(c)$ quella della
rappresentazione del bersaglio. Se inoltre il tempo di esecuzione di
$\mathcal{A}$ è polinomiale negli stessi argomenti, $\mathcal{C}$ si dice
*efficientemente* PAC-apprendibile. La più piccola dimensione del campione che
garantisce la condizione si chiama **complessità campionaria** (*sample
complexity*), $m(\varepsilon,\delta)$.

Consideriamo anzitutto il caso **consistente**, o realizzabile: $\mathcal{H}$
è finita e contiene il bersaglio, e l'algoritmo restituisce un'ipotesi con
$\hat{R}_S(h_S)=0$. In questo caso vale il risultato seguente (Mohri e
colleghi, teorema 2.5):

$$
m \ge \frac{1}{\varepsilon}\Big(\log|\mathcal{H}| + \log\frac{1}{\delta}\Big)
\quad\Longrightarrow\quad
\Pr\big[R(h_S)\le\varepsilon\big]\ge 1-\delta ,
$$

o, scritto come limite superiore del rischio,
$R(h_S)\le\frac{1}{m}\big(\log|\mathcal{H}|+\log\frac{1}{\delta}\big)$ con
probabilità almeno $1-\delta$. La dimostrazione si svolge in due passi. Nel
primo si fissa un'ipotesi cattiva qualunque, cioè un'ipotesi $h$ con
$R(h)>\varepsilon$: poiché gli esempi sono indipendenti, vale
$\Pr[\hat{R}_S(h)=0]\le(1-\varepsilon)^m$. Nel secondo si applica la
disuguaglianza dell'unione alle ipotesi cattive, che sono al più
$|\mathcal{H}|$, e si ottiene

$$
\Pr\big[\exists\, h\in\mathcal{H}:\ \hat{R}_S(h)=0 \,\wedge\, R(h)>\varepsilon\big]
\le |\mathcal{H}|\,(1-\varepsilon)^m \le |\mathcal{H}|\,e^{-\varepsilon m},
$$

e la tesi segue imponendo che quest'ultima quantità sia $\le\delta$. La
maggiorazione $1-\varepsilon\le e^{-\varepsilon}$ rende il limite appena più
largo. Ad esempio, con $|\mathcal{H}|=1000$, $\varepsilon=0{,}05$ e
$\delta=0{,}01$, la forma con $(1-\varepsilon)^m$ chiede $225$ esempi, e quella
esponenziale ne chiede $231$.

[La dipendenza da $|\mathcal{H}|$ è logaritmica]{.pt-matita}, e
$\log_2|\mathcal{H}|$ è il numero di bit che servono a indicare un'ipotesi
della famiglia. Se ogni ipotesi si descrive con $b$ bit, si ha
$|\mathcal{H}|\le 2^b$, e quindi
$R(h_S)\le\big(b\log 2+\log\frac{1}{\delta}\big)/m$. È la versione quantitativa
del rasoio di Occam: una regola corta e coerente con i dati generalizza.

Lo stesso calcolo risponde a chi osserva che in un computer ogni famiglia è
finita. Una rete con $P$ pesi a $32$ bit ha al più $2^{32P}$ configurazioni,
quindi $b=32P$. Il limite resta sopra $1$, cioè non dice niente, finché gli
esempi non sono almeno una ventina di volte i pesi ($32\log 2\approx 22$).

La dipendenza da $\varepsilon$ è invece $1/\varepsilon$. La disuguaglianza
dell'unione, inoltre, è pessimista: somma le probabilità di eventi che, per due
ipotesi quasi coincidenti, si sovrappongono quasi del tutto. L'esperimento
sulle mille soglie misura quanto questo allarghi il limite.

Quando non si suppone che la famiglia contenga il bersaglio (caso
**agnostico**, o inconsistente), si controlla, per tutte le ipotesi
contemporaneamente, la deviazione fra rischio e rischio empirico. Lo si fa
combinando la disuguaglianza di Hoeffding con quella dell'unione (Mohri e
colleghi, teorema 2.13), e si ottiene che, con probabilità almeno $1-\delta$,

$$
\forall\, h\in\mathcal{H}:\quad
R(h)\le\hat{R}_S(h)+\sqrt{\frac{\log|\mathcal{H}|+\log\frac{2}{\delta}}{2m}} .
$$

Il $2$ sopra $\delta$ viene dalle due code della disuguaglianza di Hoeffding:
il teorema controlla la deviazione in valore assoluto, cioè nei due versi,
mentre la formula ne riporta uno solo.

Nel caso agnostico cambia anche la definizione, perché può accadere che
nessuna ipotesi della famiglia abbia rischio nullo. Un algoritmo si dice
*di apprendimento PAC agnostico* se, con probabilità almeno $1-\delta$,
restituisce un'ipotesi $h_S$ con
$R(h_S)\le\min_{h\in\mathcal{H}}R(h)+\varepsilon$ (Mohri e colleghi,
definizione 2.14).

Per l'algoritmo che minimizza il rischio empirico, il limite uniforme basta a
ottenere questa garanzia. Infatti, detta $h^*$ la migliore ipotesi di
$\mathcal{H}$ e $\varepsilon_m$ la radice quadrata che compare nel limite
uniforme, usando la deviazione nei due versi si ottiene

$$
R(h_S)\le\hat{R}_S(h_S)+\varepsilon_m\le\hat{R}_S(h^*)+\varepsilon_m
\le R(h^*)+2\varepsilon_m ,
$$

e il fattore $2$ spiega perché, per garantire uno scarto di un punto dalla
migliore ipotesi, ogni stima deve stare entro mezzo punto.

Rispetto al caso consistente, il tasso passa da $1/m$ a $1/\sqrt{m}$, e per
garantire una deviazione $\varepsilon$ servono $\Theta(1/\varepsilon^2)$ esempi
invece di $\Theta(1/\varepsilon)$. La ragione è che nel caso consistente basta
escludere che un'ipotesi con rischio $\varepsilon$ abbia rischio empirico
*nullo*, un evento la cui probabilità decade come $(1-\varepsilon)^m$. Nel caso
agnostico, al contrario, si stimano frazioni non nulle, e la stima di una
frazione ha un rumore dell'ordine di $1/\sqrt{m}$.

Questo è però il tasso del caso peggiore. Se il rischio minimo
$R^*=\min_{h\in\mathcal{H}}R(h)$ è piccolo, la disuguaglianza di Bernstein dà,
per l'algoritmo che minimizza il rischio empirico, uno scarto $R(h_S)-R^*$
dell'ordine di $\sqrt{R^*\log|\mathcal{H}|/m}+\log|\mathcal{H}|/m$, a meno del
termine in $\delta$. Per $R^*=0$ il tasso torna a $1/m$.

Questi limiti valgono soltanto entro le condizioni su cui si fondano: per
$\mathcal{H}$ infinita si ha $\log|\mathcal{H}|=\infty$, e il limite non dice
niente; un campione non i.i.d., o una distribuzione di prova diversa da quella
di addestramento, lo invalidano.

Resta infine l'aspetto computazionale, che Valiant metteva in primo piano. Una
complessità campionaria polinomiale non basta a garantire l'apprendibilità
efficiente, perché trovare in $\mathcal{H}$ un'ipotesi consistente con il
campione può essere un problema intrattabile anche quando gli esempi necessari
sono pochi. La via d'uscita, quando esiste, è cercare l'ipotesi in una famiglia
più grande di quella che contiene il bersaglio.

Consideriamo ad esempio le formule booleane in forma normale disgiuntiva con
$k$ termini (si prenda $k=3$). Se l'ipotesi restituita deve essere anch'essa
una formula di quel tipo, queste formule non si possono imparare in tempo
polinomiale, a meno che $\mathrm{RP}=\mathrm{NP}$. Ciascuna di esse, però, si
può riscrivere come una $k$-CNF, e le $k$-CNF si imparano in tempo polinomiale.
Di conseguenza, se l'algoritmo restituisce una $k$-CNF, cioè un'ipotesi più
lunga, la stessa classe diventa efficientemente apprendibile (Mohri e
colleghi, §2.2, esempi 2.8 e 2.9). L'apprendimento si dice *proprio* quando
cerca l'ipotesi nella classe del bersaglio, *improprio* quando la cerca in una
famiglia più grande.

`````

Mettiamo alla prova il limite per le famiglie finite su un caso di cui si
conosce tutto: mille soglie su un segmento. Ogni regola $h_t$ risponde $1$
(sì) se $x\ge t$ e $0$ (no) altrimenti, e la soglia $t$ va da $0$ a $0{,}999$
a passi di un millesimo. Gli esempi sono numeri estratti a caso fra $0$ e $1$,
con la stessa probabilità in ogni punto. La soglia vera, quella che assegna le
etichette agli esempi, è $0{,}371$, e fa parte della famiglia.

L'errore vero di una soglia $t$ è allora la distanza $|t-0{,}371|$: la soglia
sbaglia tutti e soli i punti che cadono fra lei e la soglia vera. Poiché gli
esempi cadono ovunque con la stessa probabilità, ogni tratto del segmento ne
raccoglie una frazione pari alla sua lunghezza. Le soglie compatibili con gli
esempi sono quelle comprese fra l'esempio con etichetta $0$ più a destra e
l'esempio con etichetta $1$ più a sinistra. Per sapere se fra queste ce n'è una
cattiva, con un errore superiore al cinque per cento, basta guardare le due
estreme, che sono le più lontane dalla soglia vera e quindi sbagliano di più.

```{figure} ../figures/soglie-che-sopravvivono.svg
:name: fig-soglie-sopravvivono
:alt: "Animazione su un segmento orizzontale da zero a uno. Gli esempi compaiono a gruppi, cinque, dieci, venti, quaranta e ottanta, come puntini color terracotta se positivi e teal se negativi; una banda ocra segna le soglie ancora compatibili con tutti gli esempi e a ogni gruppo si restringe o resta ferma, senza mai allargarsi. Sopra il segmento una parentesi segna le soglie con errore al massimo del cinque per cento attorno alla soglia vera. Alla fine la banda ocra sta tutta dentro la parentesi."
:width: 96%

La banda ocra mostra le soglie ancora compatibili con tutti gli esempi, mentre
gli esempi arrivano. A ogni gruppo la banda può soltanto stringersi: si
stringe quando un esempio nuovo cade al suo interno, e così le soglie che
sbagliano più del cinque per cento ne escono una dopo l'altra. In questa
estrazione fra dieci e venti esempi nessuno cade nella banda, che resta ferma,
e con ottanta esempi non resta nessuna soglia cattiva. Questo esito non è
garantito: con ottanta esempi si verifica circa novantasette volte su cento.
```

La {numref}`fig-soglie-sopravvivono` mostra una sola estrazione, che non basta
a dire quanto spesso una soglia cattiva sopravviva. Il programma calcola
anzitutto il limite nelle sue due forme. La forma con $(1-\varepsilon)^m$
richiede $225$ esempi; quella esponenziale, con $e^{-\varepsilon m}$, è più
comoda da scrivere ma un poco più larga, e ne richiede $231$. Poi il programma
ripete l'esperimento su ventimila campioni per ciascun numero di esempi, e
conta in quanti di essi sopravvive una soglia cattiva.

Nel caso delle soglie, in particolare, questa probabilità si calcola con una
formula esatta: una soglia cattiva sopravvive soltanto se nessun esempio cade
in uno dei due tratti accanto alla soglia vera, larghi ciascuno $0{,}05$ più la
distanza fra due soglie vicine (un millesimo). Il programma calcola anche
questa probabilità, e ripete il calcolo con soglie dieci volte più fitte.

```python
import numpy as np
from math import ceil, log

rng = np.random.default_rng(0)
N_IPOTESI = 1000                         # soglie t = 0,000; 0,001; ...; 0,999
VERA = 0.371                             # la soglia che genera le etichette
EPS, DELTA = 0.05, 0.01

# gli esempi che chiede il limite per le famiglie finite, nelle due forme
m_esatto = ceil(log(DELTA / N_IPOTESI) / log(1 - EPS))
m_bound = ceil((log(N_IPOTESI) + log(1 / DELTA)) / EPS)
print(f"conto con (1-eps)^m: {m_esatto} esempi; con e^(-eps m): {m_bound}")
print(f"con un milione di ipotesi: {ceil(log(DELTA / 1e6) / log(1 - EPS))} esempi")
print(f"con eps = 0,01: {ceil(log(DELTA / N_IPOTESI) / log(1 - 0.01))} esempi")

def quota_di_fallimenti(m, prove=20_000):
    """Su quanti campioni di m esempi sopravvive una soglia compatibile con
    tutti gli esempi ma con errore vero oltre EPS (l'errore di t è |t - VERA|)."""
    x = rng.random((prove, m))
    positivo = x >= VERA
    ultimo_neg = np.where(~positivo, x, -1.0).max(axis=1)
    primo_pos = np.where(positivo, x, 2.0).min(axis=1)
    griglia = np.arange(N_IPOTESI) / N_IPOTESI
    # le soglie compatibili sono quelle in (ultimo_neg, primo_pos]
    piu_bassa = np.searchsorted(griglia, ultimo_neg, side="right")
    piu_alta = np.searchsorted(griglia, primo_pos, side="right") - 1
    peggiore = np.maximum(VERA - griglia[piu_bassa], griglia[piu_alta] - VERA)
    return (peggiore > EPS + 1e-12).mean()

print(f"con {m_bound} esempi sopravvive una soglia cattiva nel "
      f"{quota_di_fallimenti(m_bound):.2%} dei campioni")
for m in (40, 80, 100, 120):
    print(f"  con {m:>3} esempi: {quota_di_fallimenti(m):.2%}")

# il conto esatto: nessun esempio nei due tratti larghi EPS + 1/N_IPOTESI
def p_fallimento(m, largo=EPS + 1 / N_IPOTESI):
    return 2 * (1 - largo) ** m - (1 - 2 * largo) ** m

for m in (80, 100, 102, 120):
    print(f"  esatto, {m:>3} esempi: {p_fallimento(m):.2%}")

# senza la regola giusta nella lista: la stima di ogni errore deve stare entro 0,005
dev = 0.005
print(f"caso agnostico, deviazione {dev}: "
      f"{ceil((log(N_IPOTESI) + log(2 / DELTA)) / (2 * dev**2))} esempi")

# quanto conta la griglia: con soglie più fitte i due tratti si stringono appena
for n_soglie in (1000, 10_000):
    m_min = next(m for m in range(1, 1000)
                 if p_fallimento(m, EPS + 1 / n_soglie) < 0.01)
    print(f"{n_soglie:>6} soglie: {m_min} esempi per scendere sotto l'1%")
```

```text
conto con (1-eps)^m: 225 esempi; con e^(-eps m): 231
con un milione di ipotesi: 360 esempi
con eps = 0,01: 1146 esempi
con 231 esempi sopravvive una soglia cattiva nel 0.00% dei campioni
  con  40 esempi: 22.80%
  con  80 esempi: 3.08%
  con 100 esempi: 0.97%
  con 120 esempi: 0.33%
  esatto,  80 esempi: 3.02%
  esatto, 100 esempi: 1.06%
  esatto, 102 esempi: 0.96%
  esatto, 120 esempi: 0.37%
caso agnostico, deviazione 0.005: 244122 esempi
  1000 soglie: 102 esempi per scendere sotto l'1%
 10000 soglie: 104 esempi per scendere sotto l'1%
```

Il limite è corretto, ma chiede più esempi del necessario. Per scendere sotto
l'uno per cento di fallimenti bastano infatti poco più di cento esempi, meno
della metà dei $231$ chiesti dal limite. La formula esatta ne indica $102$, e
le ventimila prove se ne discostano soltanto quanto ci si aspetta da
un'estrazione casuale: con cento esempi danno lo $0{,}97\%$, contro
l’$1{,}06\%$ della formula.

Il limite è così largo perché, fra mille soglie, due soglie vicine sbagliano
quasi sugli stessi punti, mentre la disuguaglianza dell'unione, che somma le
probabilità delle singole soglie, le conta come se sbagliassero su punti
sempre diversi.

Il calcolo per il caso agnostico misura invece quanti esempi in più servono
quando la regola giusta non è fra le candidate. L'aggettivo *agnostico* dice
che non si presume niente su dove stia. Per distinguere una regola che sbaglia
il cinque per cento da una che sbaglia il sei, ciascuna stima deve stare entro
mezzo punto dal valore vero, metà del punto che separa le due regole. Con
questa precisione gli esempi necessari diventano più di duecentoquarantamila.

Resta un ostacolo che nessun esperimento può aggirare: le soglie erano mille
soltanto perché le si è prese su una griglia. Senza la griglia una soglia può
stare in qualunque punto del segmento, e allora le ipotesi sono infinite e il
limite per le famiglie finite non si applica più.

Eppure un centinaio di esempi basta comunque, e il loro numero dipende
pochissimo da quanto è fitta la griglia: con diecimila soglie al posto di
mille ne servono $104$ anziché $102$, perché le soglie vicine si comportano
come una soglia sola. Per tradurre questa osservazione in un numero bisogna
smettere di contare le regole, e contare invece che cosa le regole fanno sui
dati.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Imparare «probabilmente, approssimativamente» vuol dire accettare un errore
  piccolo e fissato, e pretendere di restarci dentro quasi sempre. Non si può
  chiedere di riuscirci sempre, perché il caso può fornire esempi sfortunati.
- Con un numero finito di regole candidate, fra le quali c'è la regola giusta,
  il calcolo dell'investigatore dice quanti esempi servono. Raddoppiare le
  regole richiede pochi esempi in più; pretendere un errore cinque volte più
  piccolo ne richiede cinque volte tanti.
- Se la regola giusta non è fra le candidate, gli esempi necessari crescono
  molto più in fretta (nell'esempio, da centinaia a centinaia di migliaia):
  stringere dieci volte la precisione richiesta li moltiplica per cento
  anziché per dieci. E se gli esempi futuri provengono da un'altra sorgente,
  il calcolo non vale più.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- PAC: $\Pr_{S\sim\mathcal{D}^m}[R(h_S)\le\varepsilon]\ge 1-\delta$ per ogni
  $\mathcal{D}$ e ogni bersaglio, con $m$ polinomiale in $1/\varepsilon$, in
  $1/\delta$ e nelle dimensioni dell'esempio e del bersaglio; l'apprendibilità
  efficiente richiede anche un tempo di calcolo polinomiale.
- $\mathcal{H}$ finita, caso consistente:
  $m\ge\frac{1}{\varepsilon}(\log|\mathcal{H}|+\log\frac{1}{\delta})$, con
  tasso $1/m$. Caso agnostico: $R(h)\le\hat{R}_S(h)+\varepsilon_m$ per ogni
  $h$, con $\varepsilon_m=\sqrt{(\log|\mathcal{H}|+\log\frac{2}{\delta})/(2m)}$
  e tasso $1/\sqrt{m}$; per l'algoritmo che minimizza il rischio empirico,
  $R(h_S)\le\min_{\mathcal{H}}R+2\varepsilon_m$.
- $\log|\mathcal{H}|$ si interpreta come un numero di bit (rasoio di Occam); la
  disuguaglianza dell'unione è pessimista quando le ipotesi sono correlate, e
  per $\mathcal{H}$ infinita il limite non dice niente.
```
`````

Una famiglia finita è un caso di scuola: le rette del piano sono infinite, e lo
sono anche le configurazioni dei pesi di una rete neurale, se i pesi si
considerano continui. Il passo che rende la teoria utile è accorgersi che una
famiglia infinita, osservata attraverso un campione finito, si comporta come
una famiglia finita, e poi misurare quanto è grande questa famiglia.
