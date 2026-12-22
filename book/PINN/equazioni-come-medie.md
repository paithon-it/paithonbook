---
titolo_ricerca: "Equazioni come medie: PINN senza griglia"
descrizione: "Come certe equazioni alle derivate parziali diventano medie di
  cammini casuali e come una rete può impararle tutte insieme col metodo di
  Galerkin profondo."
---
# Quando un'equazione è una media

Nel 1905 Albert Einstein pubblicò un articolo sul moto irregolare dei granelli
sospesi in un liquido. È lo stesso moto che Robert Brown aveva osservato al
microscopio quasi ottant'anni prima, nelle particelle uscite da granelli di
polline sospesi in acqua. Si tratta del moto browniano, che la {doc}`prima via
dei modelli a energia </ModelliEnergia/oltre-la-partizione>` ha incontrato con
Langevin. Ogni granello riceve spinte casuali dalle molecole che lo urtano.
Einstein mostrò che una folla di granelli spinti in questo modo si allarga
secondo la stessa equazione che descrive il calore in una sbarra. Mostrò anche
che la distanza tipica dal punto di partenza cresce come la radice quadrata del
tempo: in un tempo quattro volte più lungo i granelli si allontanano il doppio,
in un tempo nove volte più lungo il triplo {cite}`einstein1905bewegung`.

Da allora lo stesso fenomeno si può leggere in due modi. Da una parte c'è
un'equazione alle derivate parziali, che lega il modo in cui il calore cambia
nel tempo al modo in cui è distribuito nello spazio; dall'altra c'è una folla
di cammini casuali. Le due letture si corrispondono: la densità della folla
obbedisce all'equazione del calore, e la temperatura in un punto si ottiene
come una media calcolata sulla folla.

Le {doc}`PINN </PINN/overview>` lasciano aperta una questione, quella delle
equazioni con molte variabili, cioè in dimensione alta. In questo caso le
griglie dei metodi classici diventano impraticabili, perché il numero dei nodi
cresce in modo esponenziale con la dimensione; d'altra parte, la
{doc}`PINN costruita per la molla </PINN/come-funziona>` ha appena mostrato
quanto sia fragile una rete che minimizza il residuo su un campione di punti.

La lettura attraverso i cammini offre un'altra strada per un'intera famiglia di
equazioni, le **equazioni di diffusione**, che descrivono come una grandezza si
spande nello spazio, come fa il calore in una sbarra. La formula di
**Feynman-Kac** esprime la soluzione in un punto come una media su cammini
casuali. Una media non ha bisogno di una griglia, perché si stima campionando:
si estrae un certo numero di cammini e si fa la media dei loro risultati.
L'errore di questa stima diminuisce al crescere del numero di cammini, e
diminuisce con la stessa velocità in qualunque dimensione, cioè qualunque sia
il numero delle variabili. Si possono poi addestrare delle reti a riprodurre
quella media, ma l'errore di una rete ha anche altre componenti, e su quelle
la dimensione può tornare a pesare.

## Il calore come media dei cammini

Riprendiamo l'equazione del calore per una sbarra. In ogni punto la temperatura
cambia nel tempo in proporzione a quanto è curvo, in quel punto, il profilo
delle temperature lungo la sbarra, e il fattore di proporzionalità è la
diffusività del materiale. In formula l'equazione è
$\partial u/\partial t = \alpha\,\partial^2 u/\partial x^2$, con la
temperatura iniziale $u(x, 0) = \varphi(x)$ assegnata. Qui $u$ è la
temperatura, $\partial^2 u/\partial x^2$ è la derivata seconda lungo la
sbarra, che misura quanto il profilo è curvo, $\alpha$ è la diffusività e
$\varphi$ è il profilo da cui si parte.

`````{tab} Elementare

Per sapere quanto è calda la sbarra nel punto $x$ dopo un tempo $t$ si può fare
a meno dell'equazione. Da $x$ si fanno partire tanti camminatori ubriachi: a
ogni istante ciascuno fa un piccolo passo a caso, a destra o a sinistra, e in
media i passi a destra sono tanti quanti quelli a sinistra. Al tempo $t$ ci si
ferma, si guarda qual era la temperatura *iniziale* nel punto in cui è arrivato
ogni camminatore, e si fa la media di questi valori. [Quella media è la
temperatura in $x$ al tempo $t$]{.pt-matita}. Ad esempio, se tre camminatori
arrivano in punti dove all'inizio c'erano $10$, $20$ e $30$ gradi, la stima è
$20$ gradi.

I camminatori percorrono all'indietro il viaggio del calore. Il calore che al
tempo $t$ si trova in $x$ è arrivato dai punti in cui finiscono i camminatori;
e poiché un passo a caso verso destra è probabile quanto uno verso sinistra, il
percorso da $x$ a uno di quei punti ha la stessa probabilità del percorso
inverso, da quel punto a $x$.

La media funziona perché i camminatori si comportano come il calore. Più passa
il tempo, più si allontanano dal punto di partenza, e la media mescola le
temperature iniziali di tratti sempre più larghi della sbarra: è il calore che
si spande e attenua le differenze. Come aveva visto Einstein, la distanza
raggiunta cresce come la radice quadrata del tempo. Più precisamente, il
quadrato della distanza dal punto di partenza vale in media $2\alpha t$: cresce
quindi in proporzione al tempo e alla diffusività $\alpha$, e in una sbarra in
cui il calore si diffonde in fretta i camminatori arrivano lontano in poco
tempo.

In un caso il calcolo si fa a mano: quando la temperatura iniziale è uguale al
quadrato della posizione. Un camminatore partito da $x$ arriva nel punto $x$
più il suo spostamento, e la temperatura iniziale che legge lì è il quadrato di
questa somma. La media dei quadrati è allora il quadrato di $x$ più la media
del quadrato dello spostamento, cioè $x^2 + 2\alpha t$; il doppio prodotto si
annulla, perché lo spostamento è positivo e negativo con la stessa probabilità.
Partendo da $x = 0{,}3$ e con $2\alpha t = 0{,}5$, il valore esatto è
$0{,}3^2 + 0{,}5 = 0{,}59$. All'inizio in $0{,}3$ c'erano soltanto $0{,}09$
gradi: la temperatura è salita perché dai tratti più caldi è arrivato più
calore di quanto se ne sia andato verso quelli più freddi. Con duecento
camminatori la media vale $0{,}599$ ({numref}`fig-cammini-che-fanno-la-media`).

Il metodo si estende ad altre sbarre. Se la temperatura agli estremi è tenuta
fissa, un camminatore che raggiunge un estremo si ferma lì e riporta la
temperatura di quell'estremo. Se un tratto della sbarra assorbe calore, come un
pezzo bagnato che l'acqua raffredda, ogni camminatore parte con un gettone che
vale 1 e che perde valore per ogni istante trascorso in quel tratto. Chi non vi
passa torna con il gettone intero, chi vi resta a lungo può tornare con mezzo
gettone, e in quel caso la temperatura che riporta conta la metà nella media.
Se invece una resistenza scalda la sbarra dall'interno, sempre con la stessa
forza, ogni camminatore raccoglie qualche grado lungo la strada e lo aggiunge
alla temperatura che riporta.

Il metodo non funziona, però, nelle sbarre in cui il calore prodotto dipende
dalla temperatura in un modo che non è una proporzione fissa, come in una
reazione chimica che si avvia solo oltre una certa temperatura. In questo caso,
per sapere quanto vale il gettone, bisognerebbe conoscere già la temperatura,
cioè proprio la risposta che si cerca.

`````

`````{tab} Superiore

Sia $\mathbf{W}_s$ un processo di Wiener in $\mathbb{R}^d$, e sia $u$ la
soluzione di $\partial_t u = \alpha\,\Delta u$ con $u(\mathbf{x}, 0) =
\varphi(\mathbf{x})$, dove $\varphi$ è continua e $u$ ha crescita al più
polinomiale. Il vincolo di crescita serve a garantire l'unicità: senza di esso
l'equazione del calore su $\mathbb{R}^d$ ha più soluzioni, e la formula
individua quella a crescita al più polinomiale. Sotto queste ipotesi si ha

$$
u(\mathbf{x}, t) = \mathbb{E}\big[\varphi\big(\mathbf{x} + \sqrt{2\alpha}\,\mathbf{W}_t\big)\big]
= \mathbb{E}\big[\varphi\big(\mathbf{x} + \sqrt{2\alpha t}\,\mathbf{Z}\big)\big],
\qquad \mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d).
$$

**Dimostrazione.** Applichiamo il lemma di Itô. Fissati $\mathbf{x}$ e $t$, il
processo $v_s = u\big(\mathbf{x} + \sqrt{2\alpha}\,\mathbf{W}_s,\ t - s\big)$,
per $0 \le s \le t$, ha differenziale $\mathrm{d}v_s = \big(\alpha\Delta u -
\partial_t u\big)\,\mathrm{d}s + \sqrt{2\alpha}\,\nabla u \cdot
\mathrm{d}\mathbf{W}_s$ (il $\sqrt{2\alpha}$ serve a far uscire dal termine di
Itô, $\tfrac12 \cdot 2\alpha\,\Delta u$, l'operatore
dell'equazione), e il termine in $\mathrm{d}s$ si annulla perché $u$ risolve
l'equazione. Resta un integrale stocastico, che è una martingala locale, e la
crescita al più polinomiale di $u$ basta a farne una
martingala vera, per cui $\mathbb{E}[v_t] = v_0$, cioè
$\mathbb{E}[\varphi(\mathbf{x} + \sqrt{2\alpha}\,\mathbf{W}_t)] = u(\mathbf{x},
t)$.

L'estensione della formula a un'equazione con un potenziale porta il nome di
Mark Kac, che la studiò nel 1949 per mezzo della trasformata di Laplace
{cite}`kac1949distributions`. Kac si ispirava agli integrali sui cammini che
Feynman aveva appena pubblicato {cite}`feynman1948spacetime` e che lui stesso
aveva sentito esporre a Cornell, dove insegnavano entrambi. Come la scrivono
oggi i manuali, per $\partial_t u = \alpha\Delta u - V u$ la formula diventa

$$
u(\mathbf{x}, t) = \mathbb{E}\Big[\varphi(\mathbf{X}_t)\,
\exp\Big(-\int_0^t V(\mathbf{X}_s)\,\mathrm{d}s\Big)\Big],
\qquad \mathbf{X}_s = \mathbf{x} + \sqrt{2\alpha}\,\mathbf{W}_s .
$$

In generale, in presenza di una deriva e di una diffusione che dipendono dal
punto, al posto del moto browniano compare la soluzione di un'equazione
differenziale stocastica, come le {doc}`SDE della
diffusione </ModelliDiffusione/sde-e-ode>`. Allo stesso modo, al posto
dell'operatore $\alpha\Delta$ compare il generatore infinitesimale del
processo, cioè l'operatore che, applicato a $f$, dà la derivata rispetto al
tempo della media $\mathbb{E}[f(\mathbf{X}_t)]$ all'istante iniziale. Con
condizioni di Dirichlet sul bordo di un dominio, il cammino si arresta al tempo
di uscita e riporta il valore assegnato sul bordo. Una sorgente $f(\mathbf{x})$
che non dipende da $u$, sommata al secondo membro, aggiunge infine alla
variabile di cui si prende la media il termine $\int_0^t
f(\mathbf{X}_s)\,\exp\big(-\int_0^s
V(\mathbf{X}_r)\,\mathrm{d}r\big)\,\mathrm{d}s$.

Le due letture del fenomeno, attraverso la densità e attraverso le medie,
corrispondono a due equazioni diverse, l'una duale dell'altra. La densità $p_t$
del processo obbedisce all'equazione di Fokker-Planck, l'equazione in avanti
già scritta per le SDE della diffusione, che con deriva nulla e coefficiente di
diffusione $g = \sqrt{2\alpha}$ coincide con l'equazione del calore. La formula
di Feynman-Kac risolve invece l'equazione all'indietro di Kolmogorov, che
governa le medie. Per il calore le due equazioni coincidono perché il nucleo è
simmetrico, $p_t(\mathbf{x}, \mathbf{y}) = p_t(\mathbf{y}, \mathbf{x})$; con
una deriva generica non coincidono.

La rappresentazione vale per le equazioni *lineari* paraboliche e, usando i
tempi di uscita, per quelle lineari ellittiche. Per le equazioni semilineari,
$\partial_t u = \alpha\Delta u + F(u, \nabla u)$ con $u(\cdot, 0) = \varphi$,
la media semplice non basta, e serve un'equazione differenziale stocastica
all'indietro (*backward stochastic differential equation*, BSDE), che ha per
incognita una coppia di processi.
Posti $Y_s = u(\mathbf{X}_s, t - s)$ e $\boldsymbol{\zeta}_s =
\sqrt{2\alpha}\,\nabla u(\mathbf{X}_s, t - s)$, lo stesso lemma di Itô dà

$$
\mathrm{d}Y_s = -F\big(Y_s, \boldsymbol{\zeta}_s/\sqrt{2\alpha}\big)\,\mathrm{d}s
+ \boldsymbol{\zeta}_s \cdot \mathrm{d}\mathbf{W}_s,
\qquad Y_t = \varphi(\mathbf{X}_t),
$$

con $Y_0 = u(\mathbf{x}, t)$. Per $F = 0$ si ritrovano la martingala di prima
e la formula di Feynman-Kac.

Il metodo **deep BSDE** {cite}`han2018solving` tratta $Y_0$ come un parametro,
rappresenta $\boldsymbol{\zeta}_s$ con una rete a ogni passo della
discretizzazione in tempo, simula il processo in avanti e minimizza
$\mathbb{E}\big|Y_t^\theta - \varphi(\mathbf{X}_t)\big|^2$. Provato in cento
dimensioni, ottiene errori relativi fra lo $0{,}17$ e lo $0{,}46\%$.

Per la formula di Feynman-Kac, il caso senza potenziale è il teorema 8.1.1 di
Øksendal, enunciato per $\varphi$ di classe $C^2$ a supporto compatto, e
l'estensione alla crescita polinomiale è standard; il caso con il potenziale è
il suo teorema 8.2.1 {cite}`oksendal2003stochastic`.

`````

```{figure} ../figures/cammini-che-fanno-la-media.svg
:name: fig-cammini-che-fanno-la-media
:alt: "Animazione in due pannelli. A sinistra, da un punto sull'asse verticale partono gruppi di venti cammini casuali teal che si aprono a ventaglio fino al tempo t, dove ciascuno lascia un punto. A destra una retta tratteggiata segna il valore esatto della soluzione, attorno a essa una fascia ocra si stringe man mano che i cammini aumentano, e una spezzata terracotta segue la media della condizione iniziale nei punti di arrivo: dopo 200 cammini sta dentro la fascia, vicino al valore esatto."
:width: 100%

A sinistra, i cammini casuali che partono dal punto $x_0 = 0{,}3$, a gruppi di
venti, fino al tempo $t$. A destra, con il numero di cammini in orizzontale, la
media della temperatura iniziale $\varphi(y) = y^2$ nei punti di arrivo; la
linea tratteggiata è il valore esatto, e la fascia è l'intervallo entro cui la
media cade quasi sempre (due deviazioni standard della media), che si stringe
come uno diviso la radice del numero di cammini.
```

## La dimensione non entra nell'esponente

La dimensione è il numero delle variabili, tempo escluso: una sbarra ne ha una,
una piastra due, una stanza tre, e il prezzo di un'opzione su cento titoli di
borsa ne ha cento. La media si stima con $N$ cammini indipendenti, e il suo
errore diminuisce come uno diviso la radice del numero di cammini: con cento
volte più cammini, l'errore diventa dieci volte più piccolo. In formula,
l'errore scende come $\sigma/\sqrt{N}$. Vale per ogni media di campioni
indipendenti, perché la media di $N$ campioni ha varianza $\sigma^2/N$: la
{doc}`legge dei grandi numeri </Matematica/probabilita-statistica>` garantisce
che la media converge, e questa varianza dice quanto in fretta.

Il numeratore $\sigma$ è la deviazione standard di $\varphi$ nei punti di
arrivo, e misura quanto sono disperse le temperature iniziali lette alla fine
dei cammini. La dimensione dello spazio può renderlo più grande o più piccolo,
ma non cambia la velocità con cui l'errore diminuisce. Entra invece nel costo
di ogni cammino, che in $d$ dimensioni richiede di estrarre $d$ numeri: il
lavoro totale cresce come $N\,d$, in modo lineare nella dimensione, mentre una
griglia con dieci nodi per lato ne ha $10^d$.

`````{tab} Elementare

Per sapere quanto sono alti in media gli italiani non si misurano tutti gli
italiani: si fa un sondaggio, se ne misurano mille scelti a caso, e la media di
quei mille sbaglia di poco. Di quanto sbagli dipende soltanto da due cose. La
prima è quanto le altezze sono diverse fra loro: se fossero tutti alti uguale,
basterebbe misurare una persona sola. La seconda è quante persone si misurano,
e qui la regola è precisa: per sbagliare dieci volte meno ne servono cento
volte di più. L'errore non dipende da quante informazioni si annotano su
ciascuno, come l'età, la regione, la professione o il numero di scarpe:
annotarne di più allunga un po’ il lavoro per ogni persona, ma non richiede di
misurare più persone.

Una griglia, invece, funziona come un censimento per caselle. Ad esempio, dieci
classi d'età per dieci regioni per dieci professioni fanno mille caselle, e in
ogni casella serve almeno una persona; con dieci informazioni da annotare, le
caselle diventano dieci miliardi. Nel calcolo della temperatura i camminatori
sono le persone del sondaggio, e le variabili del problema sono le informazioni
annotate su ciascuna. Ogni camminatore estrae a caso un passo per ogni
direzione, cioè per ogni variabile, e il suo costo cresce con il numero delle
direzioni; l'errore della media resta legato al numero di camminatori che si
fanno partire.

Il sondaggio ha però due limiti. Il primo è che dà la temperatura in un punto
solo, e per averla in un altro punto bisogna ripeterlo. Il secondo si presenta
quando una corrente spinge i camminatori in modo diverso da un posto
all'altro: allora bisogna farli avanzare a piccoli passi, ricalcolando la
spinta a ogni passo. La media contiene così anche l'errore dovuto alla
lunghezza dei passi, e per dimezzarlo servono passi lunghi la metà, cioè il
doppio dei calcoli per ogni camminatore.

`````

`````{tab} Superiore

Siano $Y_i = \varphi(\mathbf{x} + \sqrt{2\alpha t}\,\mathbf{Z}_i)$, per
$i = 1, \dots, N$, variabili indipendenti con media $u(\mathbf{x}, t)$ e
varianza $\sigma^2$. Lo stimatore $\hat u_N = \frac{1}{N}\sum_i Y_i$ è
corretto e ha errore quadratico medio $\sigma^2/N$; per il teorema del limite
centrale, inoltre, $\hat u_N \pm 1{,}96\,\hat\sigma/\sqrt{N}$ è un intervallo
di confidenza asintotico al 95%. Per un errore $\varepsilon$ servono dunque
$N \sim (\sigma/\varepsilon)^2$ cammini, ciascuno dei quali richiede $d$
gaussiane: il costo è $O(d\,\sigma^2\varepsilon^{-2})$, contro gli
$O(\varepsilon^{-d/p})$ nodi di una griglia con un metodo di ordine $p$. La
dimensione entra in $\sigma^2$ e nel costo del singolo cammino, ma non
nell'esponente. Ad esempio, con $\varphi = \|\mathbf{x}\|^2$,
$\|\mathbf{x}\| = 1$ e $2\alpha t = 1/2$ si ha $\sigma^2 = 2 + d/2$, che è
lineare in $d$.

L'equazione del calore è un caso favorevole, perché $\mathbf{X}_t$ si campiona
esattamente in un solo passo. In generale, quando la deriva e la diffusione
dipendono dal punto, il cammino si integra con passo $h$ usando lo schema di
Eulero-Maruyama, che ha ordine debole uno {cite}`kloeden1992numerical`.
L'errore ha allora una parte statistica, $\sigma/\sqrt{N}$, e una parte
sistematica, $O(h)$, e ogni cammino richiede un numero di operazioni
proporzionale a $d\,t/h$ se la diffusione è diagonale, a $d^2\,t/h$ se è una
matrice piena. Bilanciando le due parti ($N \sim \sigma^2\varepsilon^{-2}$, $h
\sim \varepsilon$), il costo per una tolleranza $\varepsilon$ diventa
$O(d\,\varepsilon^{-3})$ nel primo caso. Il costo è maggiore che nel caso
esatto, ma resta polinomiale in $d$, e l'esponente di $1/\varepsilon$ non
dipende dalla dimensione. Rimane però il limite strutturale: la formula dà $u$
in un punto per volta.

`````

Proviamo la stima su un caso di cui si conosce la soluzione esatta: la
temperatura iniziale $\varphi(\mathbf{x}) = \|\mathbf{x}\|^2$, cioè il
quadrato della distanza dall'origine, per cui la soluzione è
$\|\mathbf{x}\|^2 + 2\alpha t\,d$. Il programma calcola la stima in un punto a
distanza $1$ dall'origine, in dimensioni da $1$ a $1000$, sempre con
diecimila cammini, e la confronta con il valore esatto.

```python
import numpy as np

rng = np.random.default_rng(0)
alfa, t, N = 0.25, 1.0, 10_000
print(f"{'dimensione':>10} {'esatta':>9} {'stima':>9} {'errore':>7}  nodi di una griglia a 10 per lato")
for d in (1, 10, 100, 1000):
    x = np.full(d, 1 / np.sqrt(d))                 # un punto a distanza 1 dall'origine
    esatta = x @ x + 2 * alfa * t * d              # la soluzione: |x|^2 + 2 alfa t d
    arrivi = x + np.sqrt(2 * alfa * t) * rng.standard_normal((N, d))
    stima = (arrivi ** 2).sum(axis=1).mean()       # la media di phi nei punti di arrivo
    print(f"{d:>10} {esatta:9.3f} {stima:9.3f} {abs(stima - esatta) / esatta:7.2%}  10^{d}")
```

```text
dimensione    esatta     stima  errore  nodi di una griglia a 10 per lato
         1     1.500     1.507   0.47%  10^1
        10     6.000     5.993   0.12%  10^10
       100    51.000    51.063   0.12%  10^100
      1000   501.000   500.518   0.10%  10^1000
```

[In mille dimensioni la stima con diecimila cammini sbaglia di un
millesimo]{.pt-matita}, mentre una griglia grossolana, con dieci nodi per lato,
avrebbe un numero di nodi pari a un uno seguito da mille zeri. In questo
esempio l'errore relativo (l'errore diviso per il valore esatto) addirittura
diminuisce al crescere della dimensione. Il motivo è che la dispersione di
$\varphi$ cresce come la radice di $d$, mentre il valore esatto cresce come
$d$, e il loro rapporto diminuisce come $1/\sqrt{d}$ (i quattro errori
stampati, che vengono da una sola estrazione ciascuno, oscillano attorno a
questo andamento). È una proprietà di $\varphi = \|\mathbf{x}\|^2$, non della
formula, e con un'altra $\varphi$ l'errore relativo potrebbe crescere.

La formula, però, dà la soluzione in *un* punto per volta: per conoscerla in
un'intera regione bisognerebbe ripetere il calcolo in ogni punto, e con molti
punti il costo tornerebbe a crescere.

## Una rete che impara tutte le medie insieme

Il **metodo di Kolmogorov profondo** {cite}`beck2021solving` supera questo
limite: fa imparare a una rete la soluzione su un'intera regione, cioè la
funzione che a ogni punto $\mathbf{x}$ associa $u(\mathbf{x}, t)$. Anche questo
metodo usa i cammini, ma non calcola mai la media dei cammini che partono da
uno stesso punto.

`````{tab} Elementare

Si sceglie un punto a caso nella regione, si fa partire da lì un camminatore
solo e si legge la temperatura iniziale nel punto in cui arriva. Per quel punto
la rete deve rispondere con un numero, e viene punita con il quadrato della
differenza fra la sua risposta e la temperatura letta. La temperatura riportata
da un camminatore solo, però, è molto rumorosa: se dallo stesso punto parte un
camminatore diverso, il numero cambia.

La rete, d'altra parte, non impara un punto alla volta. La sua risposta è una
curva liscia, quindi una correzione fatta in un punto vale anche nei punti
vicini; così, da tanti punti vicini, ciascuno con il suo camminatore, la rete
raccoglie l'effetto di tanti camminatori diversi. Poiché la punizione è il
quadrato della differenza, la risposta che le conviene dare in un punto è la
media di tutti i numeri che quel punto potrebbe ricevere, come si è visto nella
sezione che spiega {doc}`da dove viene la perdita quadratica
</RetiNeurali/da-dove-viene-la-loss>`. Quella media è proprio la temperatura
cercata.

In questo modo la rete impara la temperatura in tutti i punti insieme, anche in
dieci dimensioni, e dopo l'addestramento risponde in un attimo anche in punti
da cui nessun camminatore è mai partito. Il limite è la regione: fuori dalla
zona in cui sono stati scelti i punti, la rete non ha imparato niente.

L'errore diventa quello della rete: dipende da quanto bene la rete sa
rappresentare la temperatura e da quanto bene l'addestramento riesce a
trovarla. Il rumore dei camminatori rende soltanto più irregolari le correzioni
che la rete riceve a ogni passo. Il metodo, infine, si applica alle stesse
sbarre dei camminatori e non ad altre: dove il calore prodotto dipende dalla
temperatura in un modo che non è una proporzione fissa, non c'è una media da
cui partire, e la rete non ne ha una da imparare.

`````

`````{tab} Superiore

Sia $\boldsymbol{\xi}$ una variabile uniforme su una regione
$D \subset \mathbb{R}^d$, e sia
$Y = \varphi\big(\boldsymbol{\xi} + \sqrt{2\alpha t}\,\mathbf{Z}\big)$, con
$\mathbf{Z}$ gaussiana standard indipendente. Il problema

$$
\min_{f}\ \mathbb{E}\Big[\big(f(\boldsymbol{\xi}) - Y\big)^2\Big]
$$

ha per soluzione, in $L^2$ rispetto alla legge di $\boldsymbol{\xi}$, la media
condizionata $\mathbb{E}[Y \mid \boldsymbol{\xi}] = u(\boldsymbol{\xi}, t)$. È
il risultato della {doc}`teoria statistica della decisione
</RetiNeurali/da-dove-viene-la-loss>`, applicato a un bersaglio che è un solo
campione del cammino. Beck, Becker, Grohs, Jaafari e Jentzen parametrizzano
$f$ con una rete, stimano il rischio con minibatch di coppie
$(\boldsymbol{\xi}, Y)$ sempre nuove e lo minimizzano con la discesa del
gradiente stocastica {cite}`beck2021solving`. Sull'equazione del calore in
cento dimensioni ottengono un errore relativo $L^1$ dello $0{,}08\%$ dopo
750 000 passi.

La varianza di $Y$ attorno a $u$ entra soltanto come rumore del gradiente.
L'errore finale si compone dell'errore di approssimazione e di quello di
ottimizzazione della rete; un errore di generalizzazione distinto non c'è,
perché ogni passo vede esempi nuovi invece di tornare su un campione fisso. La
rete impara $u(\cdot, t)$ su $D$ e non fuori, e il metodo si applica alle
stesse equazioni lineari della formula su cui si fonda.

`````

Addestriamo una rete piccola sull'equazione del calore in dieci dimensioni, con
$\varphi(\mathbf{x}) = \|\mathbf{x}\|^2$ e i punti estratti a caso nel cubo
$[-1, 1]^{10}$ (ogni coordinata fra $-1$ e $1$), e la confrontiamo con la
soluzione esatta su diecimila punti nuovi. Come in ogni addestramento, i
risultati numerici cambiano leggermente da una macchina all'altra, e per
questo il codice stampa soltanto i confronti che non ne dipendono.

```python
import torch
from torch import nn

torch.manual_seed(0)
d, alfa, t = 10, 0.25, 1.0
phi = lambda y: (y ** 2).sum(dim=1, keepdim=True)                # la temperatura iniziale
esatta = lambda x: (x ** 2).sum(dim=1, keepdim=True) + 2 * alfa * t * d

rete = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                     nn.Linear(64, 1))
ottimizzatore = torch.optim.Adam(rete.parameters(), lr=1e-2)
riduci = torch.optim.lr_scheduler.StepLR(ottimizzatore, step_size=1000, gamma=0.3)
for passo in range(4000):
    X = 2 * torch.rand(1024, d) - 1                              # punti nuovi nel cubo
    Y = phi(X + (2 * alfa * t) ** 0.5 * torch.randn(1024, d))    # un cammino solo per punto
    perdita = (rete(X) - Y).pow(2).mean()
    ottimizzatore.zero_grad()
    perdita.backward()
    ottimizzatore.step()
    riduci.step()

X = 2 * torch.rand(10_000, d) - 1                                # punti mai visti
with torch.no_grad():
    u, previsto = esatta(X), rete(X)
    errore_rete = ((previsto - u).pow(2).mean() / u.pow(2).mean()).sqrt().item()
    Y = phi(X + (2 * alfa * t) ** 0.5 * torch.randn(10_000, d))
    errore_cammino = ((Y - u).pow(2).mean() / u.pow(2).mean()).sqrt().item()
    errore_phi = ((phi(X) - u).pow(2).mean() / u.pow(2).mean()).sqrt().item()
print("errore relativo della rete sotto il 3%:", errore_rete < 0.03)
print("un cammino solo sbaglia più di dieci volte tanto:", errore_cammino > 10 * errore_rete)
print("la temperatura iniziale, presa per soluzione, sbaglia più di dieci volte tanto:",
      errore_phi > 10 * errore_rete)
```

```text
errore relativo della rete sotto il 3%: True
un cammino solo sbaglia più di dieci volte tanto: True
la temperatura iniziale, presa per soluzione, sbaglia più di dieci volte tanto: True
```

Sui diecimila punti nuovi, mai usati nell'addestramento, la rete sbaglia di
meno del tre per cento. Un cammino solo, preso come risposta, sbaglia
più di dieci volte tanto, e lo stesso vale per la temperatura iniziale
scambiata per la soluzione. [La rete ha imparato la media, e non i campioni
rumorosi da cui l'ha ricavata]{.pt-matita}.

## Punti sempre nuovi: il Galerkin profondo

La lettura attraverso i cammini vale per le equazioni di diffusione. Per le
altre equazioni resta la minimizzazione del residuo, come nella PINN, e anche
in questo caso esiste un rimedio parziale al problema della dimensione.

`````{tab} Elementare

La PINN costruita per la molla controlla l'equazione in un insieme di punti
scelto una volta sola, all'inizio, e poi usa sempre quello: è come un esame con
le stesse domande a ogni appello. Il rimedio già incontrato nella
{doc}`legge dentro la loss </PINN/come-funziona>`, estrarre punti nuovi a ogni
iterazione, è il cuore di un metodo pubblicato qualche mese prima delle PINN,
il **metodo di Galerkin profondo** (*Deep Galerkin Method*). Con questo
metodo [la rete non può imparare a rispondere bene solo nei punti dell'esame,
perché l'esame cambia ogni volta]{.pt-matita}. È la stessa idea della rete che
impara la media.

Il rimedio, però, è solo parziale, perché resta un costo: per controllare
l'equazione bisogna misurare quanto la curva si piega in ogni direzione, e le
direzioni sono tante quante le dimensioni.

`````

`````{tab} Superiore

Il *Deep Galerkin Method* di Sirignano e Spiliopoulos {cite}`sirignano2018dgm`,
apparso come preprint nell'agosto 2017, tre mesi prima di quelli sulle PINN,
minimizza la stessa somma della PINN: il residuo quadratico dell'equazione più
gli scarti sulle condizioni iniziali e al bordo. La somma, però, è valutata su
punti estratti di nuovo a ogni passo da una distribuzione sul dominio, e
diventa così [una stima stocastica del funzionale integrale, e non una somma su
un insieme fisso]{.pt-matita}. La PINN di Raissi, Perdikaris e Karniadakis
{cite}`raissi2019physics` usa invece un insieme fisso di punti di collocazione,
generato una volta sola con un campionamento a ipercubo latino. Sirignano e
Spiliopoulos provano il metodo su problemi fino a 200 dimensioni, fra cui le
opzioni americane con frontiera libera.

Il nome viene dal metodo di Galerkin, che proietta l'equazione su uno spazio di
funzioni; qui l'insieme delle reti, che non è uno spazio vettoriale, prende il
posto di quello spazio, e invece di proiettare si minimizza il residuo, senza
bisogno di una griglia. Il residuo si calcola con le derivate seconde della
rete, che in dimensione $d$ aggiungono $d$ passaggi all'indietro per il
laplaciano. Nei problemi ad alta dimensione gli autori approssimano le derivate
seconde con un metodo Monte Carlo.

`````

Le due letture non si escludono a vicenda. Per un'equazione di diffusione la
formula dei cammini dà una stima del valore in un punto, con un errore che si sa
valutare, e serve anche da termine di confronto per giudicare una rete quando
la soluzione vera non è nota. Per le altre equazioni restano il residuo e una
rete che lo controlla in punti sempre nuovi.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'equazione del calore si può leggere in un secondo modo: la temperatura in
  un punto, dopo un certo tempo, è la media della temperatura iniziale nei
  punti in cui arrivano dei camminatori casuali partiti da lì.
- La media si stima con tanti camminatori, come in un sondaggio, e in qualunque
  dimensione l'errore diminuisce come uno diviso la radice del loro numero:
  nell'esempio in mille dimensioni diecimila camminatori sbagliano di un
  millesimo del valore esatto, mentre una griglia con dieci nodi per lato
  avrebbe un numero di nodi pari a un uno seguito da mille zeri. Il sondaggio
  dà però la temperatura in un punto solo, e se una corrente spinge i
  camminatori in modo diverso da un posto all'altro va fatto a piccoli passi.
- Una rete impara la temperatura in tutta una regione con un solo camminatore
  per punto: poiché è punita con il quadrato della differenza, la risposta che
  le conviene dare è la media.
- Il metodo vale per le equazioni di diffusione, purché il calore prodotto, se
  dipende dalla temperatura, ne sia una proporzione fissa. Per le altre
  equazioni si controlla quanto la rete viola l'equazione, e controllarlo in
  punti sempre nuovi aiuta quando le dimensioni sono tante.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Formula di Feynman-Kac: per $\partial_t u = \alpha\Delta u$ vale
  $u(\mathbf{x}, t) = \mathbb{E}[\varphi(\mathbf{x} + \sqrt{2\alpha
  t}\,\mathbf{Z})]$, come segue dal lemma di Itô applicato a $u(\mathbf{x} +
  \sqrt{2\alpha}\,\mathbf{W}_s, t - s)$; con un potenziale $V$ compare il peso
  $\exp(-\int_0^t V)$ di Kac.
- L'errore della stima Monte Carlo scende come $\sigma/\sqrt{N}$: la dimensione
  entra in $\sigma$ e nel costo di ogni cammino, che è lineare in $d$, ma non
  nell'esponente. Con lo schema di Eulero-Maruyama, per una SDE con diffusione
  diagonale, il costo per una tolleranza $\varepsilon$ è
  $O(d\,\varepsilon^{-3})$. Nei metodi con una rete l'errore ha anche una parte
  di approssimazione e una di ottimizzazione, e su queste la dimensione può
  tornare a pesare.
- Metodo di Kolmogorov profondo: il minimo di
  $\mathbb{E}[(f(\boldsymbol{\xi}) - \varphi(\boldsymbol{\xi} + \sqrt{2\alpha t}\,\mathbf{Z}))^2]$
  è la media condizionata, cioè $u(\cdot, t)$ su $D$.
- La rappresentazione vale per le equazioni lineari paraboliche e, con i tempi
  di uscita, ellittiche. Le semilineari si trattano con le BSDE (metodo deep
  BSDE), le altre con il residuo, che il Deep Galerkin Method stima su punti
  ricampionati a ogni passo.
```

`````

Dall'esempio della sbarra restano due risultati: la seconda lettura
dell'equazione del calore, come media su cammini casuali, e un modo di
affrontare i problemi con molte dimensioni senza passare per una griglia.
Dietro entrambi c'è un'idea che torna nelle applicazioni e nei limiti discussi
in {doc}`dove la fisica aiuta </PINN/applicazioni-limiti>`: fra le forme in cui
si può scrivere lo stesso problema, scegliere quella in cui il computer deve
fare meno lavoro.
