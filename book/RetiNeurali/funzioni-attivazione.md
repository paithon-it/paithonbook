---
titolo_ricerca: "Funzioni di attivazione: sigmoide, tanh, ReLU e softmax"
descrizione: "A che cosa servono le funzioni di attivazione in una rete neurale
  e come cambiano da sigmoide a tanh, ReLU e softmax, che dà probabilità."
---
# Funzioni di attivazione

Prendi una rete profonda, con dieci strati, migliaia di neuroni e milioni di
parametri, e togli le funzioni di attivazione. Tutta quella profondità
collassa: la rete che resta, per quanto grande, equivale a un solo strato
affine, cioè a una moltiplicazione per una matrice seguita dalla somma di un
vettore. Un modello così sa tracciare soltanto confini rettilinei.

A impedire questo collasso sono le **funzioni di attivazione** (*activation
functions*). Ciascuna introduce una non linearità che, ripetuta strato dopo
strato, trasforma una successione di moltiplicazioni in un modello capace di
riconoscere un volto o di tradurre una frase.

## Perché serve una non linearità

Senza funzione di attivazione, un neurone si limita a moltiplicare ogni numero
che riceve per un peso, che ne misura l'importanza, a sommare i risultati e ad
aggiungere un numero fisso, il suo bias. Se si raccolgono i pesi dello strato
in una matrice e i bias in un vettore, lo strato intero calcola
$\mathbf{W}\mathbf{x} + \mathbf{b}$. È un'operazione **affine**, cioè una
moltiplicazione seguita da uno spostamento fisso, anche se nell'uso comune la
si chiama lineare. [La composizione di due operazioni affini è ancora
un'operazione affine, e di conseguenza mille strati di questo tipo equivalgono
a uno solo]{.pt-matita}.

`````{tab} Elementare

Una macchinetta moltiplica il numero che riceve per un fattore e poi gli
aggiunge una quantità fissa. Mettine due in catena: la prima moltiplica per $2$
e aggiunge $1$, la seconda moltiplica per $3$ e aggiunge $1$. Insieme non fanno
niente di nuovo, perché equivalgono a una sola macchinetta che moltiplica per
$6$ e aggiunge $4$: l’$1$ aggiunto dalla prima passa per la seconda e diventa
$3$, e a questo si somma l’$1$ della seconda. Puoi metterne in fila quante
vuoi, e alla fine resta sempre una regola dello stesso tipo, «moltiplica e
aggiungi», che sul grafico è una retta. In uno strato vero le macchinette sono
i neuroni, e ciascuna riceve molti numeri: moltiplica ognuno per un suo
fattore, somma i risultati e aggiunge una sola quantità fissa. I fattori di
tutte, scritti in una tabella, formano la matrice dei pesi. La conclusione però
non cambia.

Una rete fatta solo di strati di questo tipo, per quanto profonda, non è più
potente di un neurone solo: per dividere i casi in due gruppi sa tracciare
soltanto una retta. Non potrà mai separare, ad esempio, i punti di due spirali
avvolte l'una nell'altra. Fra uno strato e l'altro serve quindi una "piega",
cioè una funzione che *storce* i numeri invece di limitarsi a moltiplicarli e
ad aggiungere qualcosa. È la funzione di attivazione, e dà alla rete la libertà
di disegnare curve.

La piega, però, non può essere una funzione qualunque. Per vederlo bisogna
guardare come è fatto uno strato: le sue macchinette sono affiancate invece che
in fila e lavorano tutte sullo stesso ingresso, qui un numero solo; il
risultato di ciascuna passa per la piega, e poi i risultati si sommano,
ciascuno con il proprio peso. Allargare lo strato vuol dire affiancare più
macchinette.

Come piega scegliamo "eleva al quadrato": è una piega vera, ma il suo grafico è
pur sempre una parabola. Chiediamo allo strato di ricalcare la curva di $x^3$
fra $-1$ e $1$, quella che sale ripida agli estremi e si appiattisce attorno
allo zero. Le macchinette si scelgono a caso, e di ciascuna si decide soltanto
quanto pesa nella somma, in modo da sbagliare il meno possibile. Con dieci
macchinette lo scarto medio è di quindici centesimi, su una curva i cui valori
stanno fra $-1$ e $1$. Con ottocento lo scarto resta di quindici centesimi.

Il motivo è che una somma di parabole è ancora una parabola, e la distanza fra
quella curva e la parabola più vicina si può calcolare prima ancora di provare:
quei quindici centesimi sono il muro che nessun allargamento supera. Con
un'altra potenza, ad esempio il cubo, il muro si ripresenterebbe davanti ad
altre curve. La ReLU, che lascia passare i numeri positivi e azzera quelli
negativi, è fatta invece di due tratti dritti uniti da un angolo: sommandone
molte si ottiene una linea spezzata che segue la curva sempre più da vicino, e
allargare lo strato serve davvero. Dieci macchinette scendono a poco più di tre
centesimi di scarto, più di quattro volte sotto il muro, e ottocento a meno di
quattro centomillesimi, quasi quattromila volte sotto.

In generale, se la piega è adatta, come la ReLU, e le macchinette affiancate
sono abbastanza, lo strato si avvicina quanto si vuole a qualunque curva
tracciata senza staccare la matita dal foglio. Questa garanzia è dimostrata, ma
afferma soltanto che uno strato capace di riuscirci esiste, e non dice quanto
debba essere largo. Per una curva che dipende da molte grandezze insieme, il
numero di macchinette necessarie può crescere enormemente.

`````

`````{tab} Superiore

In simboli, ogni strato senza attivazione calcola
$\mathbf{W}\mathbf{x}+\mathbf{b}$, cioè il prodotto per una matrice di pesi più
un vettore di bias. Consideriamo due strati di questo tipo in cascata:

$$
\mathbf{h} = \mathbf{W}^{[1]}\mathbf{x}+\mathbf{b}^{[1]},
\qquad
\hat{\mathbf{y}} = \mathbf{W}^{[2]}\mathbf{h}+\mathbf{b}^{[2]} .
$$

Sostituendo il primo nel secondo si ottiene

$$
\hat{\mathbf{y}} = \mathbf{W}^{[2]}\big(\mathbf{W}^{[1]}\mathbf{x}+\mathbf{b}^{[1]}\big)+\mathbf{b}^{[2]}
= \underbrace{\left(\mathbf{W}^{[2]} \mathbf{W}^{[1]}\right)}_{\mathbf{W}'}\,\mathbf{x}
+ \underbrace{\left(\mathbf{W}^{[2]}\mathbf{b}^{[1]}+\mathbf{b}^{[2]}\right)}_{\mathbf{b}'} .
$$

La composizione si riduce quindi a un unico strato lineare, con pesi
$\mathbf{W}'$ e bias $\mathbf{b}'$, e la profondità è soltanto apparente. Se
invece fra i due strati si introduce una non linearità $g$, ponendo
$\hat{\mathbf{y}} =
\mathbf{W}^{[2]}\,g(\mathbf{W}^{[1]}\mathbf{x}+\mathbf{b}^{[1]})+\mathbf{b}^{[2]}$,
questa fattorizzazione non è più possibile.

Non basta però che $g$ sia non lineare, come spesso si crede. Se $g$ fosse un
polinomio, ad esempio $g(x)=x^2$, uno strato nascosto calcolerebbe $\sum_i
c_i\,(w_i x + b_i)^2 + d$, dove $w_i$ e $b_i$ sono il peso e il bias
dell’$i$-esimo neurone nascosto, $c_i$ è il peso con cui l'uscita ne raccoglie
il valore e $d$ è il bias d'uscita. Comunque si scelgano questi parametri, il
risultato resta un polinomio di grado al più $2$, e di conseguenza aggiungere
neuroni non permetterebbe mai di uscire da quei polinomi.

La verifica non richiede alcun addestramento. Si prendono duemila punti
equispaziati di $[-1,1]$, si estraggono a caso i pesi e i bias dello strato
nascosto, e si ricava in forma chiusa, ai minimi quadrati, lo strato d'uscita,
che è lineare. Con $g(x)=x^2$ e la curva $x^3$, dieci neuroni e ottocento danno
lo stesso scarto quadratico medio, $0{,}151$, e questo valore è noto già prima
dell'esperimento.

Infatti la migliore approssimazione di $x^3$ con un polinomio di grado al più
$2$, in media quadratica su $[-1,1]$, è $\tfrac{3}{5}x$: è la proiezione
ortogonale sullo spazio di quei polinomi, e si ricava scrivendo $x^3$ come
combinazione di polinomi di Legendre. Lo scarto quadratico medio che resta
è

$$
\sqrt{\frac{1}{2}\int_{-1}^{1}\left(x^3 - \tfrac{3}{5}x\right)^2 dx}
= \sqrt{\frac{4}{175}} \simeq 0{,}1512 ,
$$

cioè il limite che nessun aumento della larghezza può superare (sui duemila
punti l'ottimo sta appena sopra, e arrotondato a tre cifre vale $0{,}151$). Con
la ReLU, invece, la larghezza diventa davvero utile: dieci neuroni scendono a
$3{,}32\cdot 10^{-2}$ e ottocento a $3{,}85\cdot 10^{-5}$, quasi quattromila
volte sotto quel limite.

Si noti che estrarre a caso lo strato nascosto rende il confronto più severo:
se si ottimizzassero anche i parametri di quello strato, lo scarto con la ReLU
potrebbe solo diminuire, mentre con il quadrato resterebbe comunque su quel
limite.

Nella classe delle attivazioni continue a tratti e localmente limitate, per cui
il risultato è enunciato, la condizione esatta è che $g$ non sia un polinomio.
Sotto questa condizione la rete è un **approssimatore
universale** (*universal approximator*): con abbastanza neuroni approssima con
errore arbitrariamente piccolo qualunque funzione continua su un insieme
compatto ({cite}`cybenko1989approximation` per le sigmoidali;
{cite}`leshno1993multilayer` nella forma generale, ReLU compresa). Si tratta
però di un teorema di esistenza, che per giunta non dice nulla sulla larghezza
necessaria; nel caso peggiore questa cresce esponenzialmente con la dimensione
$n$ dell'ingresso.

`````

L'esperimento che confronta le due attivazioni, il quadrato e la ReLU, richiede
poche righe di codice: lo strato nascosto si estrae a caso, e quello d'uscita
si ricava in forma chiusa ai minimi quadrati.

```python
import numpy as np

rng = np.random.default_rng(0)
x = np.linspace(-1, 1, 2000)                       # duemila punti in [-1, 1]
y = x**3

def scarto(neuroni, piega):
    """Uno strato nascosto con pesi e bias estratti a caso; lo strato
    d'uscita, che è lineare, si calcola esatto ai minimi quadrati."""
    w = rng.normal(size=neuroni)
    b = rng.uniform(-1, 1, size=neuroni)
    H = np.column_stack([piega(np.outer(x, w) + b), np.ones_like(x)])
    c, *_ = np.linalg.lstsq(H, y, rcond=None)
    return np.sqrt(np.mean((H @ c - y) ** 2))      # scarto quadratico medio

print(f"il muro dei polinomi di grado 2: {np.sqrt(4 / 175):.4f}")
pieghe = (("quadrato", np.square), ("ReLU", lambda z: np.maximum(0, z)))
for nome, piega in pieghe:
    for neuroni in (10, 800):
        s = scarto(neuroni, piega)
        print(f"{nome:>8}, {neuroni:>3} neuroni: scarto {s:.3g}")
```

```text
il muro dei polinomi di grado 2: 0.1512
quadrato,  10 neuroni: scarto 0.151
quadrato, 800 neuroni: scarto 0.151
    ReLU,  10 neuroni: scarto 0.0332
    ReLU, 800 neuroni: scarto 3.85e-05
```

Resta da stabilire quale non linearità scegliere, e il criterio viene dal modo
in cui una rete impara. Ogni peso $w$ si corregge in base alla derivata della
loss rispetto a quel peso, $\partial\mathcal{L}/\partial w$. È la pendenza vista
nella {doc}`sezione su analisi e ottimizzazione
</Matematica/analisi-ottimizzazione>`, e dice di quanto cambierebbe l'errore se
quel peso si spostasse di pochissimo. Nel loro insieme queste derivate formano
il gradiente, e le calcola la {doc}`backpropagation
</RetiNeurali/backpropagation>`, che parte dall'uscita, dove l'errore si vede, e
risale gli strati all'indietro.

Il gradiente che risale, ogni volta che attraversa una funzione di attivazione,
viene moltiplicato per la sua derivata $g'(z)$, calcolata nel punto $z$ in cui
il neurone stava lavorando. Ogni volta che attraversa uno strato viene
moltiplicato anche per la matrice dei pesi trasposta, $\mathbf{W}^\top$, perché
ogni neurone raccoglie i gradienti di tutti i neuroni a cui aveva mandato il suo
numero, ciascuno pesato con il peso del collegamento.

Dei due fattori, solo il primo dipende dalla funzione di attivazione. Dove la
funzione è ripida il gradiente passa; dove è piatta la sua derivata vale quasi
zero, e la moltiplicazione per un numero quasi nullo lo spegne. Una buona
funzione di attivazione, allora, ha derivata lontana da zero nei punti in cui i
neuroni lavorano.

Negli strati nascosti si usano tre funzioni principali, riportate nella
{numref}`fig-attivazioni`. A queste si aggiunge la softmax, che ha un compito
diverso e, in un classificatore, lavora sull'ultimo strato.

```{figure} ../figures/attivazioni-sigmoide-tanh-relu.svg
:name: fig-attivazioni
:alt: "Tre grafici affiancati: la sigmoide come curva a S tra 0 e 1, la tanh come curva a S centrata nello zero tra -1 e 1, la ReLU piatta a zero per x negative e lineare per x positive."
:width: 95%

Le tre funzioni di attivazione classiche, in tre grafici affiancati. Sull'asse
orizzontale c'è il numero che entra nella funzione, su quello verticale il
numero che ne esce, e gli assi si incrociano nello zero. Il tratto da guardare
è quello in cui ciascuna curva è piatta: in quei punti il gradiente che risale
la rete si spegne.
```

## La sigmoide: il primo interruttore morbido

La **sigmoide** (*sigmoid*) è l'attivazione con cui la backpropagation del 1986
addestrava le reti: a differenza del gradino è derivabile, cioè ha una pendenza
in ogni punto. Trasforma qualunque numero in un valore compreso fra $0$ e $1$,
e questo la rende comoda: un numero fra zero e uno si può leggere come un
interruttore acceso a metà, oppure come la risposta alla domanda «quanto sono
convinto?». È la stessa funzione della regressione logistica, il classificatore
dell’{doc}`apprendimento
supervisionato </MachineLearning/apprendimento-supervisionato>`.

`````{tab} Elementare

La sigmoide prende un numero qualsiasi e lo comprime in un valore fra $0$ e
$1$. I numeri molto negativi diventano quasi $0$, quelli molto positivi quasi
$1$, e lo zero finisce a metà strada, in $0{,}5$. È un interruttore che, invece
di scattare di colpo, passa dolcemente da spento ad acceso. Ecco qualche valore.
Per calcolarli serve una calcolatrice, perché la formula della sigmoide, che
disegna la stessa S della regressione logistica, contiene il numero $e$:

| entra | $-6$ | $-5$ | $-2$ | $0$ | $1$ | $2$ | $5$ |
|---|---|---|---|---|---|---|---|
| esce | $0{,}0025$ | $0{,}0067$ | $0{,}12$ | $0{,}50$ | $0{,}73$ | $0{,}88$ | $0{,}993$ |

Il difetto si vede guardando la curva: agli estremi diventa *piattissima*, e
quanto sia piatta si può misurare con i numeri della tabella. Vicino allo zero,
spostandosi di uno (da $0$ a $1$), l'uscita sale da $0{,}50$ a $0{,}73$, cioè di
ventitré centesimi. In fondo alla coda, con uno spostamento identico (da $-6$ a
$-5$), l'uscita sale da $0{,}0025$ a $0{,}0067$, cioè di quattro millesimi: più
di cinquanta volte meno.

Questi due numeri approssimano la pendenza, ma non sono la pendenza vera, che
misura quanto si muove l'uscita per un passo *piccolissimo*. Su un passo lungo
uno si ottiene un valore un po’ diverso: nello zero la pendenza vera è
$0{,}25$, non $0{,}23$. Nelle code la differenza resta, ma i numeri in
gioco sono tutti di pochi millesimi: la pendenza vera vale meno di tre millesimi
in $-6$ e quasi sette millesimi in $-5$, e i quattro millesimi letti sulla
tabella stanno in mezzo. Il gradiente, cioè la correzione che risale la rete
dall'errore verso i primi strati, viene moltiplicato per un numero così piccolo,
e si spegne.

Le code sono la parte peggiore, ma non sono l'unico problema, perché la
pendenza della sigmoide non supera mai un quarto. Nel suo punto migliore, lo
zero, il gradiente che la attraversa esce ridotto a un quarto, e in ogni altro
punto esce ridotto ancora di più. Con dieci strati uno dietro l'altro, ciascuno
dei quali lo riduce a un quarto, [del gradiente di partenza resta quindi un
milionesimo]{.pt-matita}.

Il primo rimedio che viene in mente, alzare i pesi per compensare, non
funziona. Pesi più grandi ingrandiscono il gradiente che li attraversa, ma
ingrandiscono anche i numeri che entrano nella funzione, e così li spingono
verso le code, dove la curva è ancora più piatta. In una rete di venti strati,
moltiplicando per quattro tutti i pesi, la parte di gradiente che sopravvive a
ogni strato sale da $0{,}24$ a poco più di $0{,}6$. Si guadagna qualcosa, ma
non basta: un fattore di questo tipo, moltiplicato venti volte per sé stesso,
vale circa un decimillesimo. Il gradiente si spegne comunque, solo un po’ più
in là.

Moltiplicando i pesi per dodici il gradiente smette di spegnersi, ma nel
frattempo più di metà dei neuroni si è bloccata su uno dei due estremi, dove la
curva è piatta, e il gradiente passa attraverso i neuroni rimasti nel mezzo.
Il difetto si è spostato, ma non è stato riparato.

`````

`````{tab} Superiore

La sigmoide logistica è

$$
\sigma(x) = \frac{1}{1+e^{-x}} \in (0,1),
\qquad
\sigma'(x) = \sigma(x)\,\big(1-\sigma(x)\big).
$$

Osserviamo che la derivata è massima nell'origine, dove vale solo $0{,}25$,
e tende a $0$ per $|x|\to\infty$: sono le code sature. Nella *backpropagation*
il gradiente che attraversa uno strato viene moltiplicato per $\sigma'$ *e* per
la matrice dei pesi. Con pesi di norma moderata, come quelli delle
inizializzazioni standard, [il fattore complessivo per strato resta quindi
sotto $1$, e il prodotto decresce esponenzialmente con la
profondità]{.pt-matita}. È il noto problema del **gradiente che svanisce**
(*vanishing gradient*), studiato da Hochreiter
{cite}`hochreiter1991untersuchungen` e da Bengio {cite}`bengio1994learning`:
nelle reti profonde gli strati vicini all'ingresso smettono di ricevere segnale
e non apprendono.

Inoltre l'uscita della sigmoide non è centrata nello zero (è sempre
positiva), e questo rallenta la convergenza della discesa del gradiente.

Il rimedio più intuitivo non funziona: il fattore $1/4$ non si compensa alzando
i pesi. Pesi più grandi aumentano il fattore dovuto alla matrice dei pesi, ma
spingono anche $z$ nelle code, dove $\sigma'$ è ancora più piccola, e a scale
moderate i due effetti si elidono in parte.

Per verificarlo consideriamo una rete di venti strati da $128$ unità, con pesi
estratti secondo l'inizializzazione di Glorot e ingressi normali standard.
Chiamiamo «fattore» il rapporto fra la norma del gradiente che esce da uno
strato verso l'ingresso e la norma del gradiente che vi è entrato dall'uscita,
mediato sugli strati. Il fattore medio per strato vale $0{,}24$, in linea con il
tetto di $1/4$; quadruplicando la scala dei pesi sale soltanto a $0{,}63$,
perché nel frattempo $\mathbb{E}[\sigma'(z)]$ scende da $0{,}23$ a $0{,}13$. Il
codice prova anche una scala dodici volte più grande, e conta le unità sature,
cioè quelle con $\sigma'(z) < 0{,}01$.

```python
import numpy as np

def sigmoide(z):
    return 1 / (1 + np.exp(-z))

def fattore_medio(scala, strati=20, n=128, esempi=256, seme=0):
    rng = np.random.default_rng(seme)
    limite = np.sqrt(6 / (n + n)) * scala          # Glorot uniforme, riscalata
    W = [rng.uniform(-limite, limite, (n, n)) for _ in range(strati)]
    a, zeta = rng.normal(size=(esempi, n)), []
    for Wl in W:                                    # andata: si tengono le z
        z = a @ Wl.T
        zeta.append(z)
        a = sigmoide(z)
    g, fattori, pendenze, sature = rng.normal(size=(esempi, n)), [], [], []
    for Wl, z in zip(reversed(W), reversed(zeta)):  # ritorno: W^T (g * sigma')
        d = sigmoide(z) * (1 - sigmoide(z))
        nuovo = (g * d) @ Wl
        fattori.append(np.linalg.norm(nuovo) / np.linalg.norm(g))
        pendenze.append(d.mean())
        sature.append((d < 0.01).mean())            # unità quasi piatte
        g = nuovo
    return np.mean(fattori), np.mean(pendenze), np.mean(sature)

for scala in (1, 4, 12):
    f, p, s = fattore_medio(scala)
    print(f"pesi x{scala}: fattore per strato {f:.2f}, E[sigma'(z)] {p:.2f},",
          f"sature {s:.0%}")
```

```text
pesi x1: fattore per strato 0.24, E[sigma'(z)] 0.23, sature 0%
pesi x4: fattore per strato 0.63, E[sigma'(z)] 0.13, sature 7%
pesi x12: fattore per strato 1.08, E[sigma'(z)] 0.05, sature 57%
```

Alzando la scala si guadagna sul modulo di $\mathbf{W}$ e si perde sulla
saturazione, ma non in pari misura: a dodici volte la scala il fattore per
strato supera già $1$. Questo però non è un rimedio: a quella scala più di metà
delle unità ha $\sigma'(z)$ sotto un centesimo, la rete lavora quasi a gradini,
e il gradiente che sopravvive passa per la minoranza di unità rimaste nel tratto
centrale della curva. In altri termini, al gradiente che svanisce si è
sostituita la saturazione e, oltre quella scala, il gradiente che esplode.

`````

## La tanh: la stessa S, ma centrata nello zero

La `tanh` (**tangente iperbolica**, *hyperbolic tangent*) ha la stessa forma a
S della sigmoide, alta il doppio, stretta la metà e centrata nello zero. I suoi
valori vanno da $-1$ a $1$ invece che da $0$ a $1$, e in questo modo corregge
uno dei difetti della sigmoide, che sta tutta sopra lo zero.

`````{tab} Elementare

Con la tanh un numero molto negativo diventa quasi $-1$, uno molto positivo
quasi $+1$, e lo zero resta zero. A differenza della sigmoide, l'uscita può
essere anche negativa: in media i valori si bilanciano attorno allo zero, e
questo aiuta la rete a imparare un po’ più in fretta.

Il motivo sta nei numeri che entrano in un neurone, che sono le uscite dello
strato precedente: con la sigmoide sono tutti positivi. La correzione di
ciascun peso del neurone è il numero che arriva attraverso quel peso,
moltiplicato per il gradiente che arriva dagli strati successivi, e questo
gradiente è lo stesso per tutto il neurone. Di conseguenza, su ogni singolo
esempio, le correzioni hanno tutte il segno di quel gradiente: i pesi salgono
tutti insieme o scendono tutti insieme. Se per migliorare bisogna alzare un
peso e abbassarne un altro, la discesa del gradiente non può andarci in linea
retta e procede a zig-zag, un passo in un verso e uno nell'altro. [Con lo zero
al centro le uscite si bilanciano, i segni delle correzioni si mescolano, e la
strada si raddrizza]{.pt-matita}.

La tanh ha anche un secondo vantaggio, che si misura come per la sigmoide.
Spostandosi di uno, da $0$ a $1$, l'uscita sale da $0$ a $0{,}76$, cioè di
settantasei centesimi, contro i ventitré della sigmoide. Nel punto migliore la
pendenza vera vale proprio $1$, quattro volte quella della sigmoide, e un
gradiente moltiplicato per uno arriva intero dall'altra parte. Resta però lo
stesso difetto: agli estremi la curva si appiattisce (da $2$ a $3$ l'uscita si
muove appena di tre centesimi), e lì il gradiente che risale la rete svanisce
di nuovo.

`````

`````{tab} Superiore

$$
\tanh(x) = \frac{e^{x}-e^{-x}}{e^{x}+e^{-x}} = 2\,\sigma(2x)-1 \in (-1,1),
\qquad
\tanh'(x) = 1-\tanh^2(x).
$$

[L'uscita è centrata nello zero, quindi i gradienti dei pesi non hanno un
segno sistematico]{.pt-matita}, e la convergenza è più regolare che con la
sigmoide {cite}`lecun1998efficient`. Si noti che la derivata raggiunge $1$
nell'origine, contro lo $0{,}25$ della sigmoide, ma satura comunque agli
estremi. Per anni la `tanh` è stata la scelta standard negli strati nascosti, e
si usa tuttora, ad esempio, nelle celle ricorrenti LSTM e GRU, che la
{doc}`sezione sui modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>` costruisce cancello per
cancello.

`````

## ReLU: la scelta di partenza delle reti profonde

Fra il 2010 e il 2012 la scelta standard diventa la **ReLU** (*Rectified Linear
Unit*), una funzione elementare che Fukushima usava già nel 1969
{cite}`fukushima1969visual`: se il numero che riceve è positivo lo lascia
passare, altrimenti lo sostituisce con zero. Non richiede alcun calcolo
complicato e, dal lato positivo, non ha tratti piatti.

`````{tab} Elementare

La ReLU lascia passare invariato un ingresso positivo e restituisce zero per un
ingresso negativo o nullo: se entra $10$ esce $10$, se entra $-3$ esce $0$.
Funziona come uno sportello che accetta i versamenti e respinge i prelievi.

È diventata la scelta di partenza delle reti profonde perché [dal lato positivo
la curva è una retta inclinata, con pendenza sempre uguale a $1$, che non si
appiattisce mai]{.pt-matita}.

La stessa misura fatta per la sigmoide lo conferma. Se l'ingresso passa da $2$
a $3$, l'uscita passa da $2$ a $3$ e cresce di uno intero; se l'ingresso passa
da $20$ a $21$, l'uscita passa da $20$ a $21$ e cresce ancora di uno intero.
Lontano dallo zero come vicino, la pendenza vale sempre $1$.

Il gradiente che risale la rete, moltiplicato per $1$, resta quello di prima.
La ReLU non lo attenua a ogni passaggio come faceva la sigmoide e quindi, se i
pesi hanno la grandezza giusta, il gradiente arriva fino ai primi strati anche
in una rete che ne ha decine, passando per gli sportelli aperti dai numeri
positivi; dove lo sportello è chiuso, invece, non passa niente. La ReLU,
inoltre, è velocissima da calcolare, perché basta un confronto con lo zero.

Anche la ReLU, però, spegne una parte del gradiente, e questo sembra riportarla
ai problemi della sigmoide. La differenza sta nel punto e nel momento in cui il
gradiente si spegne. La sigmoide lo attenuava sempre e dappertutto, riducendolo
a un quarto per strato nel caso migliore. Lo sportello, invece, o lascia
passare tutto o non lascia passare niente, e quali sportelli siano chiusi
cambia da un esempio all'altro: il gradiente che si ferma in un punto può
passare da un'altra parte e arrivare lo stesso ai primi strati. Lo sportello
chiuso ha anche un secondo effetto, che non riguarda il gradiente ma i numeri
diretti verso l'uscita: in qualunque momento buona parte dei numeri esce a
zero, e lo strato successivo riceve pochi numeri diversi da zero invece di
tutti.

Per la pendenza fa eccezione un punto solo, lo zero, dove la curva forma un
angolo: è piatta da una parte e inclinata dall'altra, e non esiste una
pendenza unica che valga per entrambi i lati. Chi la misura prendendo un
piccolo tratto a sinistra e uno a destra ottiene $0{,}5$, la media dei due
lati; il computer, che deve comunque dare una risposta, restituisce zero per
convenzione. Nessuno dei due sbaglia, e la questione non ha conseguenze
pratiche, perché con tutti i decimali in gioco un ingresso nullo non capita
quasi mai.

La ReLU comporta anche un rischio: se un neurone finisce nella zona negativa per
*tutti* gli esempi, cioè per tutti i dati con cui la rete viene addestrata, la
sua uscita è sempre zero, e anche la pendenza che vede è sempre zero. Il
neurone non riceve nessuna indicazione e nessuna correzione, e i suoi pesi
restano fermi. Un neurone in questa condizione si chiama "morto", ma spesso la
sua morte non è definitiva.

I suoi pesi, da soli, non possono riportarlo in vita; i neuroni che lo
precedono, però, continuano a cambiare e possono cominciare a mandargli numeri
diversi. Così il neurone si risveglia senza che nessuno dei suoi pesi si sia
mosso.

Il ritorno, tuttavia, non è sempre possibile. Il neurone del primo strato, se
muore, non torna più, perché prima di sé ha solo i dati, e i dati non
cambiano mai. Lo stesso vale per un neurone più interno che dà un peso negativo
a tutti i suoi ingressi e ha un bias negativo, cioè parte già sotto lo zero: i
neuroni che lo precedono sono sportelli che lasciano passare solo numeri
positivi o lo zero, e per quanto cambino non riporteranno mai il suo totale
sopra lo zero.

Per questo la **Leaky ReLU** previene il problema: anche per i valori negativi
lascia una pendenza piccola, un centesimo, e così al neurone arriva sempre un
po’ di indicazione.

`````

`````{tab} Superiore

$$
\mathrm{ReLU}(x) = \max(0,x),
\qquad
\mathrm{ReLU}'(x) = \begin{cases} 1 & x>0,\\ 0 & x<0.\end{cases}
$$

I due casi non coprono tutta la retta, e l'omissione è voluta: in $x=0$ la
derivata non esiste, perché il rapporto incrementale vale $0$ arrivando da
sinistra e $1$ arrivando da destra. Le librerie fissano un valore per
convenzione (PyTorch restituisce $0$; per `leaky_relu` restituisce $\alpha$).
La scelta è innocua, perché i punti in cui la pre-attivazione vale zero formano
un insieme trascurabile, e qualunque valore fra $0$ e $1$ è un sotto-gradiente
legittimo. C'è però una conseguenza pratica per chi verifica il gradiente a
mano: con le differenze finite centrate in zero si trova $0{,}5$, cioè la media
dei due lati, e non lo $0$ restituito dalla libreria. I due numeri non
coincidono, ma nessuno dei due è sbagliato: la differenza segnala il punto in
cui la derivata non esiste, non un errore nel codice.

[Per $x>0$ il gradiente vale $1$, quindi non c'è saturazione]{.pt-matita}, e
lungo i cammini attivi la ReLU non attenua il gradiente (possono ancora farlo
le matrici dei pesi). Questa proprietà ha contribuito, insieme
all'inizializzazione e più tardi alle connessioni residue, a rendere
addestrabili reti profonde senza pre-addestramento ({cite}`nair2010rectified`;
{cite}`glorot2011deep`; AlexNet, {cite}`krizhevsky2012imagenet`). La ReLU
induce inoltre attivazioni sparse, con molti neuroni a zero.

L'inconveniente è il fenomeno detto *dying ReLU*: un neurone la cui
pre-attivazione $z$ resta negativa su tutti i dati ha gradiente nullo rispetto
ai suoi pesi e smette di aggiornarsi. La condizione riguarda $z$, non
l'ingresso $\mathbf{x}$ (a valle di uno strato ReLU gli ingressi sono $\ge 0$
per costruzione). L'arresto, poi, riguarda i parametri del neurone e non la sua
attività: in uno strato nascosto $z$ continua a variare perché cambiano gli
strati a monte, e il neurone può riattivarsi senza che nessuno dei suoi pesi sia
cambiato.

Nel primo strato, invece, dove l'ingresso è il dato e non cambia, la morte è
definitiva. Lo è anche negli strati successivi quando il neurone ha tutti i
pesi in ingresso non positivi e il bias negativo: a valle di uno strato ReLU gli
ingressi non sono mai negativi, e quindi $z=\mathbf{w}^\top\mathbf{a}+b\le b<0$
qualunque cosa facciano gli strati a monte.

Per evitarlo, la Leaky ReLU introduce sul ramo negativo una pendenza $\alpha$
piccola, tipicamente $0{,}01$:

$$
\mathrm{LeakyReLU}(x) = \max(\alpha x,\, x),\qquad \alpha \ll 1 .
$$

Nella PReLU la pendenza $\alpha$ viene appresa. La ELU usa invece sul ramo
negativo $\alpha(e^{x}-1)$, che lontano dallo zero satura a $-\alpha$ (di
solito $\alpha=1$). Nei Transformer moderni si incontra la GELU
{cite}`hendrycks2016gaussian`, definita come $x\,\Phi(x)$, dove $\Phi$ è la
funzione di ripartizione della normale standard. È una ReLU smussata: la ReLU è
$x$ moltiplicato per un gradino, $0$ sui negativi e $1$ sui positivi, e la GELU
mette $\Phi$ al posto del gradino. Mettendo la sigmoide al posto di $\Phi$ si
ottiene la SiLU, $x\,\sigma(x)$, detta anche Swish, che compare nelle reti di
diffusione e, moltiplicata per un secondo ramo lineare, negli strati
feed-forward SwiGLU dei modelli di linguaggio recenti {cite}`shazeer2020glu`.

La derivata della GELU, $\Phi(x) + x\,\Phi'(x)$, non resta fra $0$ e $1$, a
differenza di quelle di sigmoide, `tanh` e ReLU. Vale $1/2$ nell'origine e
supera $1$, fino a circa $1{,}13$ in $x=\sqrt{2}$; diventa negativa a sinistra
del minimo della funzione ($x \approx -0{,}75$, dove la GELU vale circa
$-0{,}17$) e tende a $0$ per $x \to -\infty$. Il lato negativo, quindi, satura
come quello della ReLU, ma senza lo spigolo.

Si noti che il termine $x\,\Phi'(x)$ non va confuso con la densità della
normale, che qui indichiamo con $\Phi'$ per non usare $\varphi$ (altrove
$\varphi$ è l'attivazione dello strato d'uscita). Quel termine è una funzione
del tutto diversa dalla densità, dispari e non monotona, e chi ne disegna il
grafico partendo dalla campana ottiene una curva sbagliata.

`````

## Softmax: dalle uscite alle probabilità

Le funzioni viste finora lavorano su un numero alla volta. Quando la rete deve
scegliere fra più risposte possibili, sull'ultimo strato serve invece una
funzione che consideri *tutte* le uscite insieme e le trasformi in percentuali
che sommano a $100$: la **softmax**.

`````{tab} Elementare

Una rete deve decidere fra "gatto", "cane" e "volpe", e produce tre punteggi
grezzi, come $2{,}0$, $1{,}0$ e $0{,}1$. [La softmax li converte in tre
percentuali che sommano a $100\%$]{.pt-matita}, in questo caso $66\%$, $24\%$ e
$10\%$: dà più rilievo al punteggio più alto, ma non azzera mai del tutto gli
altri. Ogni percentuale si legge come il grado di convinzione della rete in
quella classe.

Il calcolo è lo stesso già fatto con le cartelle della posta, nella
{doc}`regressione logistica a più risposte
</MachineLearning/apprendimento-supervisionato>`: ogni punteggio diventa
l'esponente del numero $e$, che vale $2{,}718\ldots$, e ciascun risultato si
divide per il totale. In questo esempio $2{,}0$ diventa $7{,}39$, $1{,}0$
diventa $2{,}72$ (cioè $e$ stesso) e $0{,}1$ diventa $1{,}11$; la somma è
$11{,}22$, e $7{,}39 / 11{,}22$ dà il $66\%$.

Dividendo direttamente $2$ per la somma dei punteggi, $3{,}1$, si otterrebbe un
valore simile, il $64{,}5\%$. Un punteggio però può essere anche negativo, e una
percentuale negativa non avrebbe senso. L'esponenziale invece è sempre positivo,
e per questo nessuna percentuale arriva mai a zero.

Se si sottrae lo stesso numero a tutti i punteggi, le percentuali non cambiano,
perché il suo effetto si semplifica fra il numeratore e il denominatore della
divisione. Per questo, prima di calcolare gli esponenziali, si può sottrarre il
punteggio più alto, e i numeri restano piccoli.

Perché usare proprio $e$ e non un altro numero, come $10$? Con $10$ il
procedimento funzionerebbe lo stesso, e darebbe solo percentuali più
sbilanciate verso il punteggio più alto. Si sceglie $e$ perché con questa base
le pendenze con cui la rete si corregge diventano semplicissime.

`````

`````{tab} Superiore

Sia $\mathbf{z}\in\mathbb{R}^K$ il vettore dei punteggi grezzi dell'ultimo
strato, detti *logit*, dove $K$ è il numero di classi. La softmax è

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}},
\qquad \sum_{i=1}^{K}\mathrm{softmax}(\mathbf{z})_i = 1 .
$$

[È la generalizzazione multiclasse della sigmoide]{.pt-matita} (con $K=2$ si
riduce a $\sigma(z_1-z_2)$), e si usa insieme alla loss di cross-entropia. Si
noti che è invariante per una traslazione comune dei logit,
$\mathrm{softmax}(\mathbf{z}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{z})$,
perché $e^{c}$ si semplifica fra numeratore e denominatore. L'esponenziale di
logit grandi, però, va in overflow, e la soluzione standard sfrutta questa
invarianza sottraendo il massimo, $z_i \leftarrow z_i - \max_j z_j$: il
risultato non cambia, e il calcolo diventa numericamente stabile. È
l'accorgimento noto come *log-sum-exp*, discusso nella sezione di
{doc}`analisi numerica </Matematica/analisi-numerica>`.

`````

## Quale usare, in pratica

Nella maggior parte dei casi ci si può orientare così:

| Dove | Scelta consigliata | Perché |
|---|---|---|
| Strati nascosti (scelta di partenza) | ReLU | veloce, e dal lato positivo non si appiattisce mai |
| Strati nascosti, neuroni "morti" | Leaky ReLU | un po’ di pendenza anche sui negativi |
| Celle ricorrenti (le LSTM e le GRU della sezione sui modelli di sequenza, nel capitolo sul linguaggio naturale) | tanh + sigmoide | uscita centrata; la sigmoide fa da rubinetto, perché moltiplicare per un numero fra $0$ e $1$ è decidere quanta informazione lasciar passare |
| Uscita, scelta fra due risposte (classificazione binaria) | sigmoide | una probabilità, mai $0$ né $1$ |
| Uscita, scelta fra più risposte (classificazione multiclasse) | softmax | una percentuale per ciascuna delle classi in gioco |
| Uscita, previsione di un numero (regressione) | nessuna (lineare) | il valore può essere qualunque numero |

In sintesi, [negli strati nascosti parti dalla ReLU e la cambi solo se i
risultati non ti convincono]{.pt-matita}. Sull'uscita, invece, la funzione
dipende dal problema e non dal gusto.

## In pratica, con NumPy

In NumPy ogni funzione richiede una riga, tranne la softmax, che ne richiede
tre e ha bisogno di due precauzioni. La prima è sottrarre il punteggio più alto
prima di calcolare gli esponenziali: i numeri restano piccoli, il calcolo non
va fuori scala e il risultato non cambia. La seconda è indicare su quali numeri
fare la somma. Senza questa indicazione, se si passa alla funzione un gruppo di
esempi tutti insieme, le percentuali sommano a $100$ sull'intero gruppo invece
che su ciascun esempio: il risultato è sbagliato, ma non compare nessun
messaggio d'errore.

```python
import numpy as np

def sigmoide(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)                      # già in NumPy

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)   # pendenza alpha sui negativi

def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)   # stabilità numerica
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)    # una riga per esempio

print(softmax(np.array([2.0, 1.0, 0.1])))
```

```text
[0.65900114 0.24243297 0.09856589]
```

Sono le percentuali di gatto, cane e volpe per i punteggi $2{,}0$, $1{,}0$ e
$0{,}1$, con tutti i decimali; arrotondate, diventano $66$, $24$ e $10$.

PyTorch, di cui parla il {doc}`capitolo che porta il suo nome
</PyTorch/overview>`, è un *framework*, cioè una libreria per costruire e
addestrare reti neurali. Con PyTorch non serve implementare queste funzioni a
mano: esistono come funzioni (`torch.relu`, `torch.tanh`, `torch.sigmoid`,
`torch.softmax`) o come moduli da inserire fra gli strati (`nn.ReLU()`,
`nn.Sigmoid()`), e sono già scritte nella forma numericamente stabile.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Fra uno strato e l'altro serve una piega, cioè una funzione di attivazione:
  senza, dieci strati uno dopo l'altro equivalgono a uno solo, e tutta la
  profondità non serve a niente. La piega però non può essere qualunque: se è
  una parabola, allargare lo strato non serve più, perché una somma di parabole
  è ancora una parabola.
- La sigmoide e la tanh comprimono i numeri fra due estremi, e vicino agli
  estremi diventano piatte: lì la rete non trova più nessuna pendenza da
  seguire e smette di imparare. La tanh funziona un po’ meglio perché è
  centrata sullo zero. Alzare i pesi per compensare non aiuta, perché spinge i
  numeri verso le code, dove la curva è ancora più piatta.
- La ReLU ("se è positivo lascialo passare, altrimenti zero") non si appiattisce
  mai dal lato positivo e si calcola con un solo confronto: è la scelta di
  partenza, e uno degli elementi che hanno reso possibili le reti profonde. La
  Leaky ReLU rimedia ai neuroni che restano bloccati a zero.
- Sull'ultimo strato di un classificatore si usa la softmax, che trasforma i
  punteggi grezzi in percentuali che sommano a $100$.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Senza una non linearità fra gli strati, una rete profonda si riduce a un
  singolo strato lineare, e la profondità diventa inutile. Non basta però che
  la funzione sia non lineare: deve essere non polinomiale, altrimenti
  aumentare la larghezza non serve a niente.
- La sigmoide e la tanh saturano agli estremi e sono soggette al gradiente che
  svanisce (*vanishing gradient*); la tanh ha almeno il vantaggio di essere
  centrata nello zero. Alzare i pesi per compensare non aiuta, perché sposta il
  problema dal modulo di $\mathbf{W}$ alla saturazione.
- La ReLU ($\max(0,x)$) non satura dal lato positivo ed è molto rapida da
  calcolare: è la scelta di partenza negli strati nascosti, e uno degli
  elementi che hanno reso addestrabili le reti profonde. La Leaky ReLU rimedia
  ai neuroni "morti", cioè quelli con pre-attivazione negativa su tutto il
  dataset.
- La softmax trasforma i logit dell'ultimo strato in probabilità che sommano a
  $1$, e va calcolata nella forma numericamente stabile.
```

`````
