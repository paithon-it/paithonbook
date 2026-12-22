---
titolo_ricerca: "GAN: l'addestramento avversario passo per passo"
descrizione: "Come si addestra una GAN passo per passo: il gioco minimax fra le
  due reti, generatore e discriminatore, l'addestramento alternato e come si
  stabilizza."
---
# Come funziona l'addestramento avversario

Quella sera a Montréal è nata un'idea, che ora esaminiamo una parte alla volta.
Un dato nuovo non ha un originale con cui confrontarlo punto per punto, e al
posto di quel confronto le GAN affiancano alla rete che genera una seconda
rete, che ha il solo compito di smascherarla {cite}`goodfellow2014generative`.

Indichiamo le due reti con una lettera: il generatore è $G$ e il
discriminatore è $D$. Nella storia del falsario e dell'esperto d'arte, il
falsario è $G$ e l'esperto è $D$. Per ciascuna delle due reti cominciamo da ciò
che riceve in ingresso e da ciò che restituisce in uscita.

## Il generatore: dal rumore al dato

Il generatore riceve in ingresso un vettore $\mathbf{z}$ di numeri estratti a
caso, detto *rumore*. Il termine non ha a che fare con il suono: indica che
quei numeri non portano alcuna informazione sul dato. Dal rumore il generatore
ricava un dato sintetico $\tilde{\mathbf{x}}$, che deve sembrare autentico.

`````{tab} Elementare

Il falsario, $G$, lavora bendato: [non vedrà mai nemmeno un quadro
autentico]{.pt-matita}, e la benda è una scelta deliberata del progetto. Gli si
consegna una manciata di numeri estratti a sorte, ogni volta diversi, e da quei
numeri deve ricavare qualcosa di sensato, per esempio l'immagine di un volto.
All'inizio produce macchie informi. Con l'allenamento impara a trasformare i
numeri in volti sempre più plausibili, e a numeri diversi fa corrispondere
volti diversi: per questo $G$ genera *varietà*, e non una sola immagine
ripetuta.

Il falsario però sa soltanto produrre volti: ne dipinge uno, ma non sa dire
quanto quel volto sia probabile. Alla fine lo si giudica sull'insieme: i volti
che produce, presi tutti insieme, devono somigliare al mucchio dei volti veri.

`````

`````{tab} Superiore

Il generatore è una funzione $G(\mathbf{z};\theta_G)$, parametrizzata da una
rete neurale, che porta un vettore di rumore $\mathbf{z}\in\mathbb{R}^L$ nello
spazio dei dati, dove $L$ è la dimensione dello spazio latente:

$$
\mathbf{z} \sim p_z(\mathbf{z}) \quad\longmapsto\quad \tilde{\mathbf{x}} = G(\mathbf{z}) .
$$

Il vettore $\mathbf{z}$ è estratto da una distribuzione a priori (*prior*)
semplice, tipicamente $p_z=\mathcal{N}(\mathbf{0}, \mathbf{I})$ o una uniforme.
Si noti che $G$ definisce implicitamente una distribuzione $p_G$ sullo spazio
dei dati: propagando attraverso la rete campioni di $\mathbf{z}$ si ottengono
campioni di dati sintetici. [L'obiettivo dell'addestramento è far convergere
$p_G$ verso la distribuzione reale $p_{\text{dati}}$]{.pt-matita}, senza mai
scriverne esplicitamente la densità; per questo si parla di modello *generativo
implicito*.

`````

## Il discriminatore: dal dato alla probabilità

Il discriminatore svolge il compito opposto, che è anche il più familiare: è un
classificatore binario, una rete che assegna ogni ingresso a una di due classi,
in questo caso «reale» e «generato».

`````{tab} Elementare

Davanti a $D$, l'esperto d'arte, passano dei quadri: metà sono veri, presi dal
dataset (la raccolta di esempi autentici), e metà sono falsi, prodotti da $G$.
Su ciascun quadro l'esperto deve rispondere a una sola domanda: *è autentico?*
La risposta è un numero fra $0$ e $1$, che esprime quanto l'esperto è sicuro:
un valore vicino a $1$ significa "sono quasi certo che sia reale", un valore
vicino a $0$ "sono quasi certo che sia un falso". L'esperto impara a non farsi
ingannare nel modo consueto: dopo ogni quadro gli si dice se ha indovinato, e
lui affina l'occhio.

`````

`````{tab} Superiore

Il discriminatore è una funzione $D(\mathbf{x};\theta_D)\in[0,1]$ che stima la
probabilità che $\mathbf{x}$ provenga dai dati reali e non da $G$. La
formulazione rigorosa usa una mistura: il campione proviene metà delle volte
dal dataset e metà dal generatore, e $D$ stima la probabilità *a posteriori*
che la sorgente sia quella reale, dato il campione:

$$
D(\mathbf{x}) \approx P(\text{reale} \mid \mathbf{x}) .
$$

Si tratta di un classificatore addestrato con la consueta *cross-entropy*
binaria, che spinge $D(\mathbf{x})\to 1$ sugli esempi reali e
$D(G(\mathbf{z}))\to 0$ su quelli sintetici. L'uscita in $[0,1]$ si ottiene
applicando una sigmoide al punteggio grezzo dell'ultimo strato, il *logit*.
Nell'implementazione la sigmoide viene inglobata nella loss
(`nn.BCEWithLogitsLoss`), come si fa di solito in PyTorch per ragioni di
stabilità numerica.

`````

Messi uno di fronte all'altro, $G$ e $D$ formano la GAN completa, rappresentata
nella {numref}`fig-gan-architettura`.

```{figure} ../figures/gan-architettura.svg
:name: fig-gan-architettura
:alt: "Schema di una GAN: un vettore di rumore z entra nel generatore, che produce un dato falso; dati falsi e dati reali entrano nel discriminatore, che restituisce una probabilità reale/falso; in basso una freccia tratteggiata riporta i gradienti dell'errore dal discriminatore al generatore."
:width: 90%

Architettura di una GAN. Il generatore trasforma il rumore in un dato
sintetico; il discriminatore riceve dati reali e dati sintetici e stima, per
ciascuno, quanto è probabile che sia autentico. La freccia tratteggiata in
basso è la correzione che dal giudizio torna indietro fino al generatore, e il
suo nome tecnico è gradiente; non è disegnata la freccia con cui il
discriminatore corregge sé stesso.
```

Si noti che fra i dati reali e il generatore non passa nessuna freccia: [$G$
non copia i dati e non si confronta con essi, e tutto ciò che ne sa gli arriva
attraverso il gradiente di $D$]{.pt-matita}. Si tratta di una scelta di
progetto. Se $G$ vedesse i campioni reali, il modo più semplice di ingannare
$D$ sarebbe riprodurne uno, e il modello restituirebbe i dati su cui è stato
addestrato; tenuto lontano dai dati, $G$ è costretto a generare.

I dati entrano nel gioco da un lato solo, quello di $D$, che a ogni passo viene
addestrato anche su campioni reali. Nella funzione di valore questo lato
corrisponde al termine $\mathbb{E}_{\mathbf{x}\sim p_{\text{dati}}}[\log
D(\mathbf{x})]$, l'unico in cui compaia $p_{\text{dati}}$.

`````{tab} Elementare

Se il falsario lavora bendato, da dove entrano nel gioco i quadri veri? Entrano
attraverso l'esperto: a ogni turno, oltre ai falsi, gli si mostrano dei quadri
autentici, e anche su quelli viene corretto. È l'unico momento in cui qualcuno,
nella stanza, vede un quadro vero.

Quanto conti questo momento si capisce provando a toglierlo. Un esperto
allenato soltanto sui falsi impara una sola regola: «ogni quadro del falsario è
falso». Il falsario allora cambia maniera, e l'esperto boccia anche quella; il
falsario ne prova un'altra, e così via. I due si rincorrono senza fine fra
tutti i quadri possibili, e niente li spinge verso i quadri veri, perché
nessuno dei due ne ha mai visto uno. Se il turno sui quadri autentici torna al
suo posto, la rincorsa prende una direzione: l'esperto impara com'è fatto un
quadro vero, e il falsario, cercando di ottenere da lui il giudizio «vero», si
avvicina ai quadri veri.

`````

`````{tab} Superiore

Il ruolo del termine sui dati si vede togliendolo. Senza
$\mathbb{E}_{\mathbf{x}\sim p_{\text{dati}}}[\log D(\mathbf{x})]$ la funzione
di valore si riduce a $\mathbb{E}_{\mathbf{z}\sim p_z}[\log(1 -
D(G(\mathbf{z})))]$, che $D$ massimizza ponendo $D \equiv 0$ sul supporto di
$p_G$ e lasciandolo libero altrove. Nessuna grandezza del gioco dipende più da
$p_{\text{dati}}$, e quindi nessun equilibrio, se esiste, ha motivo di trovarsi
in $p_G = p_{\text{dati}}$. Nella dinamica $G$ insegue le regioni in cui $D$
non è ancora nullo, e $D$ le azzera non appena $G$ vi arriva. Con il termine,
invece, il discriminatore ottimo è $D^* = p_{\text{dati}}/(p_{\text{dati}} +
p_G)$, come si ricava studiando il gioco minimax, e il gradiente che $G$ riceve
punta verso le regioni in cui $p_{\text{dati}}$ prevale su $p_G$.

`````

## Il gioco minimax

La funzione di valore $V(D,G)$ è quella del gioco a somma zero introdotto
nell’{doc}`apertura del capitolo </GAN/overview>`, e qui ne esaminiamo la
struttura interna. Il nome *minimax*, contrazione di *minimo* e *massimo*,
indica l'ordine in cui la funzione si ottimizza: per ciascun generatore si
prende il discriminatore che porta $V$ al massimo, e fra tutti i generatori si
cerca quello per cui quel massimo è il più basso. Nel codice il minimax non
compare scritto da nessuna parte, perché le due reti si correggono un passo
alla volta: [il minimax descrive il punto in cui la partita andrebbe a finire,
non il percorso per arrivarci]{.pt-matita}.

`````{tab} Elementare

Il minimax si capisce con due numeri. Supponiamo che il falsario possa
scegliere fra due maniere di dipingere, e che l'esperto migliore lo smascheri
nove volte su dieci se usa la prima, sei volte su dieci se usa la seconda. Il
falsario non conta su un esperto distratto: per ciascuna maniera considera il
caso peggiore che gli può capitare, e sceglie la seconda, quella in cui il caso
peggiore è meno grave. La sua scelta è il minimo fra i massimi, ed è questo a
dare il nome al gioco.

I punti si segnano su un unico tabellone: l'esperto ne guadagna ogni volta che
indovina, sui quadri autentici come sui falsi, e ogni punto che l'esperto perde
va al falsario. Il falsario però può influire soltanto su metà del tabellone:
sui giudizi dati ai quadri autentici non ha alcun potere, e l'unica cosa che
dipende da lui è il giudizio sui suoi quadri.

Resta da dire che cosa il falsario cerca di far scendere. Quando di fronte c'è
l'esperto migliore possibile, il tabellone misura quanto i quadri del falsario,
presi tutti insieme, sono lontani dal mucchio dei quadri veri, e raggiunge il
valore più basso solo quando i due mucchi coincidono. In quel punto il gioco è
in *equilibrio*, come in una partita a testa o croce: l'esperto può soltanto
tirare a indovinare, al cinquanta per cento su ogni quadro.

Questo vale per un esperto ideale, a cui sono concessi qualunque criterio e una
pazienza infinita. L'esperto reale è una rete con un numero finito di pesi, e
somiglia all'ideale solo fin dove i suoi pesi glielo consentono. Sapere dove si
trova il valore più basso, poi, non garantisce di raggiungerlo, e il duello
reale a volte non lo raggiunge.

`````

`````{tab} Superiore

$G$ e $D$ giocano un gioco minimax sulla funzione di valore

$$
\min_{G}\ \max_{D}\ V(D,G) =
\mathbb{E}_{\mathbf{x}\sim p_{\text{dati}}}\big[\log D(\mathbf{x})\big]
+ \mathbb{E}_{\mathbf{z}\sim p_z}\big[\log\big(1 - D(G(\mathbf{z}))\big)\big] .
$$

Qui $p_{\text{dati}}$ è la distribuzione dei dati reali, $p_z$ il prior del
rumore, $D(\mathbf{x})$ la probabilità di autenticità stimata dal
discriminatore e $G(\mathbf{z})$ il campione generato. $D$ massimizza $V$:
cerca di rendere grande $D(\mathbf{x})$ sui campioni reali e
$1-D(G(\mathbf{z}))$ su quelli generati; $G$ minimizza il secondo termine,
l'unico che dipenda da esso, e quindi spinge $D(G(\mathbf{z}))\to 1$.

La dimostrazione di Goodfellow si svolge in due passaggi, che rifacciamo per
intero: il secondo stabilisce *che cosa* minimizzi una GAN, un risultato che si
cita spesso e si deriva di rado. Prima però enunciamo le ipotesi, che non sono
innocue. Si suppone che le due reti abbiano **capacità illimitata**, cioè che
$D$ sia una funzione qualsiasi a valori in $[0,1]$ e non una rete con un numero
finito di pesi, e che le distribuzioni in gioco abbiano una densità nello
spazio dei dati, cioè rispetto alla misura di Lebesgue. Nel caso reale cadono
tutte e due: la prima perché i pesi sono in numero finito, la seconda per la
ragione esposta nella sezione «Quando il duello si inceppa».

**Primo passaggio: il discriminatore ottimo.** Fissato $G$, il secondo
integrale si può riscrivere nello spazio dei dati anziché in quello del rumore,
perché propagare $\mathbf{z}$ attraverso $G$ definisce $p_G$:

$$
\begin{aligned}
V(D,G) &= \int p_{\text{dati}}(\mathbf{x})\log D(\mathbf{x})\,d\mathbf{x}
        + \int p_z(\mathbf{z})\log\big(1-D(G(\mathbf{z}))\big)\,d\mathbf{z} \\
       &= \int \Big[\, p_{\text{dati}}(\mathbf{x})\log D(\mathbf{x})
        + p_G(\mathbf{x})\log\big(1-D(\mathbf{x})\big) \Big]\,d\mathbf{x}.
\end{aligned}
$$

È a questo punto che serve l'ipotesi di capacità illimitata. Poiché $D$ non ha
vincoli, l'integrale si massimizza massimizzando l'integrando punto per punto,
cioè scegliendo separatamente per ogni $\mathbf{x}$ il numero $u =
D(\mathbf{x}) \in [0,1]$ che rende massima $a\log u + b\log(1-u)$, con $a =
p_{\text{dati}}(\mathbf{x})$ e $b = p_G(\mathbf{x})$. Derivando rispetto a $u$:

$$
\frac{d}{du}\big[a\log u + b\log(1-u)\big] = \frac{a}{u} - \frac{b}{1-u} = 0
\;\Longleftrightarrow\; a(1-u) = b\,u \;\Longleftrightarrow\; u = \frac{a}{a+b},
$$

e la derivata seconda $-a/u^2 - b/(1-u)^2$ è negativa, quindi quel punto è un
massimo e non un minimo. Ne segue

$$
D^*(\mathbf{x}) = \frac{p_{\text{dati}}(\mathbf{x})}{p_{\text{dati}}(\mathbf{x}) + p_G(\mathbf{x})},
$$

cioè l'ottimo bayesiano per la mistura di dati reali e generati. Il calcolo
vale dove $a+b>0$: fuori dall'unione dei due supporti l'integrando è nullo e
$D^*$ non è definito, ed è per questo che gli enunciati seguenti dicono «sul
supporto dei dati» e non «ovunque».

**Secondo passaggio: che cosa resta da minimizzare.** Sostituendo $D^*$ in $V$
si ottiene una funzione del solo generatore, che chiamiamo $C(G) = V(D^*,G)$:

$$
C(G) = \mathbb{E}_{\mathbf{x}\sim p_{\text{dati}}}\!\Big[\log \frac{p_{\text{dati}}}{p_{\text{dati}}+p_G}\Big]
     + \mathbb{E}_{\mathbf{x}\sim p_G}\!\Big[\log \frac{p_G}{p_{\text{dati}}+p_G}\Big].
$$

Il passaggio decisivo consiste nel far comparire la mistura $m =
(p_{\text{dati}}+p_G)/2$, dividendo per $2$ numeratore e denominatore dentro
ciascun logaritmo: $\frac{p}{p_{\text{dati}}+p_G} =
\frac{1}{2}\cdot\frac{p}{m}$. Il fattore $\tfrac12$ esce da ciascuno dei due
termini come un $-\log 2$, e restano due divergenze di Kullback-Leibler:

$$
C(G) = -\log 4 + \mathrm{KL}\big(p_{\text{dati}} \,\|\, m\big) + \mathrm{KL}\big(p_G \,\|\, m\big)
     = -\log 4 + 2\,\mathrm{JSD}\big(p_{\text{dati}} \,\|\, p_G\big),
$$

dove l'ultima uguaglianza è la definizione stessa della divergenza di
Jensen-Shannon, $\mathrm{JSD}(p\,\|\,q) = \tfrac12\mathrm{KL}(p\,\|\,m) +
\tfrac12\mathrm{KL}(q\,\|\,m)$. La $\mathrm{JSD}$ è non negativa e si annulla
se e solo se le due distribuzioni coincidono, quindi $C(G)$ ha minimo globale
$-\log 4 \approx -1{,}386$, raggiunto se e solo se $p_G = p_{\text{dati}}$. In
quel punto $D^*(\mathbf{x})=\tfrac{1}{2}$ sul supporto dei dati, cioè il
discriminatore non è più in grado di distinguere.

Questa però è una *caratterizzazione* dell'ottimo, e non garantisce che
l'addestramento lo raggiunga. La prova di convergenza dell'articolo suppone che
a ogni passo $D$ raggiunga il proprio ottimo dato $G$, e soprattutto che a
muoversi sia la densità $p_G$, rispetto alla quale $V$ è convessa.
Nell'addestramento reale, invece, si muovono i parametri $\theta_G$ di una
rete, e rispetto a questi la convessità su cui poggia la dimostrazione non vale
più. Lo scrivono gli autori stessi, subito dopo la dimostrazione: usare un
percettrone multistrato per definire $G$ introduce molti punti critici nello
spazio dei parametri, e le reti funzionano bene in pratica «despite their lack
of theoretical guarantees».

`````

Un solo fotogramma non basta a descrivere questo gioco, perché ciò che conta è
il movimento: il falso che si avvicina al vero e il discriminatore che perde
terreno. La {numref}`fig-gan-inseguimento` lo rappresenta su un caso molto
piccolo, in sette tappe successive.

Il caso è piccolo perché al posto delle immagini, che hanno milioni di pixel,
ogni esempio è un numero solo, come l'altezza di una persona o la temperatura
di un giorno. In questo modo i dati si possono disegnare: si segna su una retta
il punto in cui cade ciascun esempio e si guarda dove i punti si addensano. Si
ottiene una curva a campana, alta dove gli esempi sono fitti e bassa dove sono
radi; è la forma che assume quasi sempre un insieme di misure, con molti valori
vicini al centro e pochi agli estremi. Nella figura le campane sono due: quella
dei dati veri, che resta ferma, e quella dei dati prodotti dal generatore, che
si muove.

```{figure} ../figures/gan-inseguimento.svg
:name: fig-gan-inseguimento
:alt: "Due pannelli sovrapposti. Sopra, la campana dei dati veri sta ferma al centro mentre quella del generatore, all'inizio spostata a sinistra e più larga, si sposta e si stringe fino a coprirla. Sotto, la curva del verdetto parte a gobba, alta dove prevalgono i dati veri e bassa dove prevale il generatore, e si appiattisce fino a diventare la retta orizzontale a un mezzo; è disegnata solo nel tratto in cui almeno una delle due campane ha densità apprezzabile."
:width: 92%

Sopra: i dati veri restano fermi e il generatore li insegue. Sotto: il verdetto
migliore che il discriminatore possa dare contro quel generatore. Finché le due
campane sono separate il verdetto è netto; quando si sovrappongono vale un
mezzo ovunque, come il lancio di una moneta.
```

Il pannello inferiore mostra il verdetto migliore possibile contro quel
generatore, il discriminatore ottimo $D^*(x) =
p_{\text{dati}}(x)/\big(p_{\text{dati}}(x) + p_G(x)\big)$, che è calcolato e
non disegnato a mano: in ogni punto si prende l'altezza della curva dei dati
veri e la si divide per la somma delle due altezze. Ad esempio, dove la curva
vera è alta $3$ e quella del generatore $1$, il verdetto è $3/(3+1) = 0{,}75$.
Dove cadono solo esempi veri il rapporto vale uno, dove cadono solo esempi
generati vale zero, e dove le due curve hanno la stessa altezza vale un mezzo.

In ogni punto conta quindi quale delle due curve prevale, e di quanto, e non la
distanza fra i due picchi. Dove le due curve hanno la stessa altezza il
verdetto vale un mezzo anche se lì cadono pochissimi esempi, e dove una delle
due prevale il verdetto si allontana da un mezzo anche se le curve sono quasi
sovrapposte.

`````{tab} Elementare

Nell'animazione si muovono insieme due cose, da guardare una alla volta.

La prima è il **confine**, cioè il punto in cui il verdetto vale un mezzo: lì
l'esperto smette di dire "falso" e comincia a dire "vero". All'inizio il
confine sta a sinistra, perché è a sinistra che il falsario mette la maggior
parte dei suoi quadri; poi scivola verso destra, man mano che il falsario
avanza.

La seconda è l’**altezza della gobba**, cioè la sicurezza massima con cui
l'esperto dice "vero". Nella prima tappa la gobba arriva a $0{,}93$, quasi la
certezza; nell'ultima è scesa a $0{,}50$, che non esprime alcuna certezza.
Mentre il confine si sposta la gobba si abbassa, e quando arriva a un mezzo il
confine scompare: non perché l'esperto lo collochi nel posto sbagliato, ma
perché un posto giusto non esiste più.

La curva in basso, infine, si interrompe prima del bordo: dove non cade quasi
nessun esempio, né vero né falso, non c'è niente da giudicare. Lì il calcolo
darebbe comunque un numero, e direbbe «certamente falso» in una zona dove non
c'è nulla.

`````

`````{tab} Superiore

Il pannello inferiore è il $D^*$ ricavato nel primo passaggio della
dimostrazione, valutato sulle due gaussiane del pannello superiore. I dati veri
seguono $\mathcal{N}(0,\ 0{,}55^2)$ e restano fermi; il generatore parte da
$\mathcal{N}(-1{,}75,\ 1{,}05^2)$ e raggiunge i dati in sette tappe, con media
e deviazione standard interpolate linearmente. Due grandezze variano insieme.

La prima è il **punto di indifferenza**, in cui $D^*=\tfrac12$ e quindi
$p_{\text{dati}}=p_G$. Nelle prime sei tappe vale $-0{,}80$, $-0{,}72$,
$-0{,}63$, $-0{,}53$, $-0{,}42$, $-0{,}29$ (il picco dei dati veri sta
nell'origine), e alla settima non esiste più, perché le due densità coincidono
ovunque. In realtà due gaussiane di varianza diversa si incrociano in due
punti, e il secondo cade attorno a $x \simeq 2{,}1$; lì però entrambe le
densità sono dell'ordine di $10^{-4}$, e il punto cade fuori dal tratto
disegnato.

La seconda è il **massimo di $D^*$**, cioè la massima fiducia del
discriminatore che un campione sia reale: nelle sette tappe vale $0{,}93$,
$0{,}90$, $0{,}87$, $0{,}82$, $0{,}74$, $0{,}64$, $0{,}50$. Mentre il punto di
indifferenza si sposta, il contrasto si attenua; all'ultima tappa $D^*$ è la
costante $\tfrac12$, e del confine non resta traccia.

La curva si interrompe prima del bordo per la stessa ragione per cui la
dimostrazione conclude che $D^*(\mathbf{x}) = \tfrac{1}{2}$ sul supporto dei
dati. Il rapporto fra le due densità è definito ovunque, ma dove entrambe sono
trascurabili non c'è niente da giudicare, e disegnarlo lì comunicherebbe al
lettore «certamente falso» in una regione vuota. Per questo la figura
interrompe la curva dove la densità totale scende sotto $0{,}02$.

`````

## L'addestramento alternato

I due obiettivi sono opposti: ogni passo che fa diminuire l'errore di una rete
fa aumentare quello dell'altra. Per questo $D$ e $G$ si aggiornano a turni, con
la {doc}`discesa del gradiente stocastica </RetiNeurali/backpropagation>`. A
ogni passo la rete di turno calcola il gradiente della propria loss su un
minibatch, cioè su un piccolo gruppo di esempi estratti a caso, e aggiorna solo
i propri parametri, mentre quelli dell'altra rete restano fermi; si parla per
questo di «congelamento».

Le due loss del ciclo, `loss_D` e `loss_G`, sono la funzione di valore vista
dalla parte della rete che deve farla scendere. C'è però una riserva: nel
codice il generatore misura il proprio errore in una forma particolare, la
*non-saturating loss*, per cui `loss_G` non è più esattamente l'opposto di
`loss_D` e il gioco cessa di essere a somma zero.

Il ciclo completo occupa una ventina di righe. La variabile `n` è la dimensione
del minibatch corrente, che nell'ultimo minibatch di ogni epoca può essere più
piccola (con $1000$ esempi e minibatch da $64$, l'ultimo ne contiene $40$), e
serve a preparare altrettante etichette «vero» e «falso». Il ruolo di `opt_G`,
`opt_D` e `.detach()`, e la ragione della forma scelta per la loss del
generatore, si chiariscono dopo il codice.

```{code-block} python
:class: pt-non-eseguibile

import torch
from torch import nn

# G e D sono due nn.Module, ciascuno con il proprio allenatore
# (opt_G e opt_D): aggiornare l'uno non tocca i pesi dell'altro
criterio = nn.BCEWithLogitsLoss()        # il conto dell'errore (sigmoide dentro)

for epoca in range(n_epoche):
    for batch_reale in loader:
        n = batch_reale.size(0)          # quanti esempi ci sono in questo gruppo
        uni  = torch.ones(n, 1)          # etichette "reale"
        zeri = torch.zeros(n, 1)         # etichette "falso"

        # 1) Passo del discriminatore: distinguere reale da falso
        z = torch.randn(n, dim_rumore)   # rumore
        falsi = G(z).detach()            # campioni sintetici, staccati da G
        loss_D = (criterio(D(batch_reale), uni)   # spinge D(x) -> 1
                  + criterio(D(falsi), zeri))     # spinge D(G(z)) -> 0
        opt_D.zero_grad()
        loss_D.backward()
        opt_D.step()

        # 2) Passo del generatore: ingannare D (si aggiorna solo G)
        z = torch.randn(n, dim_rumore)
        loss_G = criterio(D(G(z)), uni)  # vuole D(G(z)) -> 1
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
```

Del ciclo esaminiamo tre aspetti: che cosa torna indietro dal discriminatore al
generatore, perché i due addestramenti non si mescolano, e un piccolo
accorgimento nella loss del generatore. Il primo aspetto è il meccanismo
centrale delle GAN, e cominciamo da questo.

### Che cosa torna indietro

`````{tab} Elementare

Quando l'esperto boccia un quadro, che cosa impara il falsario? Se ricevesse
solo il verdetto ("falso"), non imparerebbe niente di utile: saprebbe soltanto
di aver sbagliato.

Per una macchina un quadro *è* un elenco di numeri, uno per ogni puntino, che
dice quanto quel puntino è chiaro o scuro. Dipingere un quadro vuol dire
scegliere quei numeri.

L'esperto è costruito in modo che gli si possa chiedere qualcosa di più preciso
di un giudizio. Per ogni singolo puntino del quadro gli si chiede: *se questo
puntino fosse un po’ più chiaro, il tuo giudizio salirebbe o scenderebbe, e di
quanto?* Posta per tutti i puntini insieme, la domanda ha una risposta lunga
quanto il quadro, che per ciascun puntino dice in che verso spostarlo e con
quanta forza. È questa risposta a tornare indietro: l'esperto non dice soltanto
"falso", ma "falso, e soprattutto a causa di *questo* puntino".

Il falsario usa questa risposta a proprio vantaggio. L'esperto l'ha data per i
propri scopi: indica come cambierebbe il *suo* giudizio, che gli serve per
smascherare i falsi. Il falsario la segue al contrario: dove l'esperto dice «se
questo puntino fosse più chiaro mi insospettirei di più», il falsario lo
scurisce.

Quell'elenco di piccoli spostamenti, uno per puntino, si chiama **gradiente**,
ed è la parola che compare nelle figure e in ogni manuale: quando si dice che
«i gradienti tornano indietro dal discriminatore al generatore», si intende
questo elenco.

Lo stesso elenco spiega perché l'esperto debba essere una rete, e non una
persona o un insieme di regole. Una persona darebbe lo stesso verdetto, e
magari un consiglio a parole ("la firma non convince"), ma non l'elenco: a un
esperto in carne e ossa non si può chiedere di quanto spostare ciascuno dei due
milioni di puntini di una fotografia. A una rete invece sì, perché una rete è
una formula, costruita apposta in modo che le si possa chiedere come cambia il
risultato quando si modifica un ingresso.

Resta da vedere come il falsario impara. L'elenco che riceve riguarda il
*quadro*: dice come dovrebbe essere il prossimo. Al falsario serve invece
sapere come cambiare *sé stesso*, cioè come ritoccare i propri pesi, e per
questo gli manca un secondo elenco. Quello però può calcolarlo da solo, senza
chiedere niente all'esperto: anche lui è una formula, e sa di quanto cambia
ciascun puntino del quadro se ritocca un certo peso.

I due elenchi si combinano con una moltiplicazione, come si vede con dei numeri
inventati. Supponiamo che schiarire di un'unità un certo puntino faccia salire
di $2$ il giudizio dell'esperto, e che aumentare di un'unità un certo peso del
falsario schiarisca quel puntino di $3$. Allora aumentare quel peso di un'unità
fa salire il giudizio di $2 \times 3 = 6$. Se il peso tocca più puntini, si fa
un prodotto per ciascuno e si sommano tutti. Il falsario ha ottenuto il dato
che gli serviva, «di quanto conviene cambiare questo peso», con prodotti in cui
il primo fattore viene dall'esperto e il secondo da lui stesso.

C'è poi una condizione nascosta, simmetrica a quella sull'esperto: il falsario
deve dipingere, e non scegliere fra cose già pronte. Il colore si può stendere
un filo di più o un filo di meno, e il fattore che il falsario calcola ha
senso. Se invece il falsario componesse testi con parole prese da un elenco, un
ritocco minuscolo a un peso o cambierebbe la parola o non cambierebbe niente, e
quel secondo fattore non esisterebbe più. Per questo le GAN sul testo hanno
sempre incontrato difficoltà.

`````

`````{tab} Superiore

Su un minibatch di $n$ esempi reali $\mathbf{x}_i$ e di $n$ rumori
$\mathbf{z}_i$, le due loss sono

$$
\mathcal{L}_D = -\frac{1}{n}\sum_{i=1}^{n}\Big[\log D(\mathbf{x}_i)
+ \log\big(1 - D(G(\mathbf{z}_i))\big)\Big],
\qquad
\mathcal{L}_G = -\frac{1}{n}\sum_{i=1}^{n}\log D(G(\mathbf{z}_i)) :
$$

la prima è l'opposto della stima di $V$ sul minibatch; la seconda non è il
secondo termine di $V$, ma la sua forma *non saturante*, quella usata nel
codice. Il gradiente che il passo di $G$ propaga si scrive, per un singolo
campione, con la regola della catena, spezzando il prodotto nel punto in cui le
due reti si collegano (sul minibatch si fa la media sui campioni):

$$
\frac{\partial \mathcal{L}_G}{\partial \theta_G} =
\frac{\partial \mathcal{L}_G}{\partial \tilde{\mathbf{x}}} \cdot
\frac{\partial \tilde{\mathbf{x}}}{\partial \theta_G},
\qquad \tilde{\mathbf{x}} = G(\mathbf{z}) .
$$

Il primo fattore è il gradiente della loss del generatore rispetto al dato
generato, e appartiene allo spazio dei dati: ha una componente per ogni numero
di $\tilde{\mathbf{x}}$ (per un'immagine, una per pixel e per canale). In
questo fattore sta la differenza fra un'informazione utile e una inutile. Il
verdetto $D(\tilde{\mathbf{x}})$ è uno scalare, mentre $\partial \mathcal{L}_G
/ \partial \tilde{\mathbf{x}}$ è un vettore che indica, componente per
componente, in che verso spostare il dato perché il verdetto scenda, e quindi,
percorso al contrario, in che verso spostarlo perché salga. Il secondo fattore
è lo jacobiano del generatore rispetto ai propri parametri, e non coinvolge
$D$: il generatore lo conosce già.

Ne discende un requisito di progetto, e non un dettaglio di implementazione:
$D$ deve essere derivabile rispetto al proprio ingresso. Un giudice umano, o un
programma basato su regole, darebbe lo stesso verdetto ma nessun vettore; la
catena si interromperebbe al primo fattore, e a $G$ non arriverebbe nulla. La
stessa scomposizione spiega perché le GAN sui dati discreti, e in primo luogo
sul testo, abbiano sempre incontrato difficoltà, e in questo caso a venire meno
è il secondo fattore. Se $\tilde{\mathbf{x}}$ è una sequenza di simboli
campionati, quel fattore non esiste, e per aggirare il problema servono
stimatori a punteggio, in stile REINFORCE, o rilassamenti continui
come Gumbel-softmax.

Un esempio minimo mostra quanto siano diverse le due informazioni. Il $D$
dell'esempio è una rete con quattro ingressi e un'uscita, il dato generato
$\tilde{\mathbf{x}}$ ha quattro componenti, e la loss è $\mathcal{L}_G$
calcolata su quel solo campione, cioè la cross-entropy rispetto all'etichetta
«reale»:

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(8)
D = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
# il dato generato, di cui si vuole il gradiente
x = torch.tensor([0.30, -0.70, 1.20, 0.10], requires_grad=True)
s = D(x)                                                    # il logit
loss_G = F.binary_cross_entropy_with_logits(s, torch.ones(1))  # verso "reale"
loss_G.backward()

print(f"verdetto D(x): {torch.sigmoid(s).item():.4f}")
print("gradiente su x:", " ".join(f"{g:+.4f}" for g in x.grad.tolist()))
x_nuovo = (x - 0.5 * x.grad).detach()                       # mezzo passo
print(f"verdetto dopo mezzo passo: {torch.sigmoid(D(x_nuovo)).item():.4f}")
```

```text
verdetto D(x): 0.4098
gradiente su x: -0.0357 -0.0814 -0.0789 +0.1584
verdetto dopo mezzo passo: 0.4179
```

Il verdetto è un solo numero, $0{,}4098$, che significa «propendo per il falso»
e nient'altro. Il gradiente sullo stesso dato è formato da quattro numeri, e
spostare il dato in verso opposto al gradiente vuol dire aumentare le prime tre
componenti e diminuire nettamente la quarta.

Spostando il dato di mezzo passo, cioè $\tilde{\mathbf{x}} \leftarrow
\tilde{\mathbf{x}} - 0{,}5\,\partial \mathcal{L}_G / \partial
\tilde{\mathbf{x}}$, il verdetto sale a $0{,}4179$. L'aumento è piccolo, perché
il passo è piccolo, ma va nella direzione voluta, e nessuno ha mai mostrato al
generatore un dato autentico.

`````

[Che $D$ restituisca a $G$ un gradiente, e non un verdetto, è necessario per
capire tutto ciò che segue]{.pt-matita}, perché i guasti dei duelli che si
inceppano sono guasti di quel gradiente. A volte il gradiente si riduce fino a
sparire (i *gradienti che svaniscono*, in inglese *vanishing gradients*), e il
generatore non sa più in che direzione muoversi; altre volte diventa grande e
cambia direzione da un passo all'altro, e l'aggiornamento diventa instabile.
Anche uno dei rimedi, il *gradient penalty*, agisce sul gradiente di $D$
rispetto al suo ingresso, e non sul verdetto: penalizza il discriminatore
quando la norma di quel gradiente si allontana da uno, per eccesso o per
difetto.

### Gli altri due dettagli

`````{tab} Elementare

Il primo dettaglio riguarda chi modifica i pesi. Nel codice non è la rete a
farlo, ma un pezzo di programma collegato a lei, che si chiama
**ottimizzatore** (`opt_G` per il falsario, `opt_D` per l'esperto). Gli
ottimizzatori non sono due personaggi nuovi della storia, ma la mano del
falsario e la mano dell'esperto: prendono le correzioni calcolate e le
applicano. Ciascuno conosce soltanto i pesi della propria rete, e così ciascuna
rete impara solo nel proprio turno: è il «congelamento» dei pesi.

Nel punto del codice in cui i falsi vengono mostrati all'esperto compare la
parola `.detach()`. Non serve a separare i due allenamenti, perché a questo
bastano i due ottimizzatori. Serve a evitare che il programma, mentre allena
l'esperto, prepari anche le correzioni per il falsario, che in quel turno
nessuno userebbe: su reti grandi il risparmio è notevole. Con le righe del
ciclo nell'ordine in cui sono scritte il risultato è lo stesso con quella
parola o senza; se qualcuno cambiasse l'ordine delle righe, diventerebbe
necessaria.

Il secondo dettaglio riguarda il modo in cui il falsario misura il proprio
errore. Nel suo turno lo misura come se i suoi falsi *dovessero* risultare
autentici, e impara da quanto il verdetto si discosta da quella risposta. Non
sta corrompendo l'esperto, che nel proprio turno continua a essere corretto con
le risposte giuste, ma sta scegliendo il metro con cui misurare sé stesso.
Sembra una sfumatura, ma cambia la domanda
che si pone all'esperto: non più «quanto è falso questo quadro?», ma «quanto
manca perché passi per vero?».

Le due domande si comportano in modo diverso dove serve. La correzione che
torna al falsario, come si è visto con l'elenco dei puntini, dice di quanto
cambierebbe il giudizio, e non quale sia il giudizio. Se l'esperto è
sicurissimo che il quadro sia falso, il suo giudizio è schiacciato contro il
fondo della scala e non può scendere oltre: un ritocco al quadro non lo sposta
affatto, e alla prima domanda la risposta resta sempre la stessa, «del tutto».
Un falsario principiante corretto in questo modo è come uno studente che prende
zero a ogni compito senza sapere quale zero fosse meno grave: non ha modo di
capire se l'ultimo ritocco andava nella direzione giusta.

[La seconda domanda non ha un fondo]{.pt-matita}, come mostrano due numeri.
Supponiamo che l'esperto dia al quadro una probabilità di essere autentico di
$1$ su $100$, e che un ritocco la porti a $2$ su $100$. Per la prima domanda
non è successo quasi niente: il quadro è passato da «falso al $99$ per cento» a
«falso al $98$ per cento», con una differenza di un centesimo. Per la seconda,
invece, il quadro ha raddoppiato le proprie probabilità, e ha fatto un passo
avanti enorme. Il ritocco e l'esperto sono gli stessi, e cambia solo la
domanda: la seconda continua a distinguere anche vicino al fondo della scala,
dove la prima non distingue più.

A rigore, però, il gioco non è più lo stesso. Il falsario non cerca più di far
scendere il punteggio che l'esperto fa salire, ma ne insegue uno suo, e il
tabellone unico non basta più a descrivere entrambi i giocatori. L'accorgimento
è già suggerito nell'articolo del 2014, e le sue conseguenze emergono quando il
duello si inceppa.

`````

`````{tab} Superiore

I due ottimizzatori garantiscono la separazione fra i due addestramenti:
`opt_D` non conosce i parametri di $G$ e viceversa, quindi nessuno dei due
passi può modificare i pesi dell'altra rete. Il `.detach()` nel passo di $D$
aggiunge un risparmio: stacca i campioni sintetici dal grafo di $G$, così il
gradiente attraverso il generatore non viene nemmeno calcolato. In questo
ciclo, senza `.detach()`, quel gradiente verrebbe calcolato, si accumulerebbe
in `.grad` e sarebbe poi azzerato da `opt_G.zero_grad()` prima di essere usato.
Il risultato numerico è identico, pesi finali di $G$ compresi, ma su una rete
grande si esegue inutilmente un intero passaggio all'indietro. Si noti però che
l'innocuità dipende dall'ordine delle righe: in una variante che azzeri i
gradienti all'inizio dell'iterazione, o che legga `.grad` fra i due passi,
`.detach()` torna necessario.

La riga `criterio(D(G(z)), uni)` contiene poi una scelta meno evidente. È la
formulazione usata nelle implementazioni con perdita logistica, come questa (la
Wasserstein GAN e le GAN con perdita *hinge*, come SAGAN e BigGAN, ne usano
altre). Chiedere che i falsi siano etichettati "reale" equivale a massimizzare
$\log D(G(\mathbf{z}))$, invece di minimizzare $\log(1-D(G(\mathbf{z})))$ come
nella formula minimax. È la *non-saturating loss*, già suggerita nell'articolo
del 2014, e la ragione per cui la si preferisce si ricava da una derivata.

Sia $s$ il logit che $D$ produce sul campione falso, cosicché $D(G(\mathbf{z}))
= \sigma(s)$. Scritte entrambe come quantità da minimizzare, le due perdite del
generatore sono $\mathcal{L}^{\text{sat}} = \log\big(1-\sigma(s)\big)$ e
$\mathcal{L}^{\text{ns}} = -\log \sigma(s)$. Ricordando che $\sigma' =
\sigma(1-\sigma)$, in ciascuna delle due derivate si semplifica un fattore
diverso di $\sigma'$, e restano

$$
\frac{\partial \mathcal{L}^{\text{sat}}}{\partial s} = -\,\sigma(s),
\qquad
\frac{\partial \mathcal{L}^{\text{ns}}}{\partial s} = -\big(1-\sigma(s)\big).
$$

Le due derivate spingono nello stesso verso (verso $s$ grande, e quindi
$D(G(\mathbf{z}))\to 1$), ma con intensità che agli estremi si scambiano.
Quando $G$ è pessimo e $D$ lo smaschera, con $D(G(\mathbf{z})) = 0{,}01$, la
prima ha modulo $0{,}01$ e la seconda $0{,}99$: novantanove volte di più. In
generale il rapporto fra le due vale $(1-\sigma)/\sigma = e^{-s}$ e cresce
senza limite man mano che $D$ si convince che il campione è falso, mentre
all'equilibrio, dove $\sigma=\tfrac12$, le due coincidono. [La loss minimax è
quindi debole dove servirebbe di più, cioè all'inizio
dell'addestramento]{.pt-matita}, e non in generale. L'articolo lo riassume con
due espressioni: «same fixed point», ma «much stronger gradients early in
learning».

Le due formulazioni però non definiscono lo stesso gioco: con la seconda il
gioco non è più a somma zero e non si può più scrivere con un'unica funzione di
valore, come osserva lo stesso Goodfellow nel suo tutorial
{cite}`goodfellow2016nips`. Arjovsky e Bottou {cite}`arjovsky2017towards`
mostrano che, se le due distribuzioni hanno densità e il discriminatore è
quello ottimo $D^*$, calcolato per il valore corrente di $\theta_G$ e tenuto
fisso durante la derivazione, il valore atteso del gradiente che il generatore
riceve con questa loss è

$$
\mathbb{E}_{\mathbf{z}\sim p_z}\big[
-\nabla_{\theta_G} \log D^*(G(\mathbf{z}))\big]
= \nabla_{\theta_G}\Big[\mathrm{KL}\big(p_G \,\|\, p_{\text{dati}}\big)
- 2\,\mathrm{JSD}\big(p_G \,\|\, p_{\text{dati}}\big)\Big] :
$$

una divergenza di Kullback-Leibler rovesciata, più un termine che spinge le due
distribuzioni ad allontanarsi. L'ipotesi delle densità è la stessa che cade
quando i dati stanno su una varietà di dimensione più bassa di quella dello
spazio, e il risultato torna nella discussione sul *mode collapse*.

`````

## Quando il duello si inceppa

In teoria il meccanismo è semplice: due reti, un punteggio e un equilibrio
verso cui tendere. In pratica le GAN si sono guadagnate la fama di essere fra
le reti più difficili da addestrare, e tre problemi si presentano con
regolarità.

`````{tab} Elementare

- **Instabilità.** I due giocatori si rincorrono senza mai fermarsi: quando uno
  migliora l'altro peggiora, e il punteggio oscilla invece di stabilizzarsi. Il
  falsario ritocca i quadri per convincere l'esperto di quel momento, ma al
  turno successivo l'esperto è cambiato, e il ritocco che prima lo convinceva
  ora lo insospettisce. Nessuno dei due ha davanti un bersaglio fermo, perché
  ciascuno sposta quello dell'altro, e i due possono allontanarsi o girare in
  tondo. Somiglia alla corsa agli armamenti in cui i due si perfezionano a
  vicenda, con la differenza che questa corsa non arriva in fondo.

  Conta poi quanto sono bravi l'uno rispetto all'altro. Quando l'esperto è
  molto più bravo del falsario si vede il rovescio della seconda domanda.
  «Quanto manca perché il quadro passi per vero?» mantiene viva la correzione
  anche quando il falsario è pessimo, ma risponde ogni volta «moltissimo», e
  correzioni tutte grandi e tutte diverse fra loro lo fanno oscillare invece di
  guidarlo. All'opposto, un esperto troppo ingenuo si lascia convincere da
  qualunque quadro, e non dice al falsario niente su che cosa correggere.

  Un ultimo ostacolo non dipende da quanto si è allenato l'esperto. Il falsario
  parte da un centinaio di numeri e deve riempire milioni di puntini: tutti i
  quadri che sa fare si descrivono con quel centinaio di numeri, e fra tutti i
  quadri possibili sono pochissimi, come i punti di un filo teso dentro una
  stanza. Anche i quadri veri, quelli che hanno un senso, sono pochissimi (o
  almeno così si suppone), e formano un altro filo. [Due fili tesi in una
  stanza non si toccano quasi mai]{.pt-matita}. All'esperto basta allora un
  dettaglio che ai falsi manca, e li boccia tutti con la stessa sicurezza, sia
  quelli venuti quasi bene sia quelli venuti malissimo. La domanda «è
  autentico?» non registra più i progressi del falsario, e alternare meglio i
  turni non risolve il problema. Per uscirne bisogna cambiare domanda, e
  chiedere quanto distano i due mucchi di quadri, quello dei veri e quello dei
  falsi.
- **Mode collapse.** Il falsario scopre *un solo* falso che inganna sempre
  l'esperto, e si limita a rifarlo. Di conseguenza $G$ genera sempre la stessa
  immagine, o pochissime varianti, e perde tutta la varietà dei dati reali.
  Giocando a turni, il falsario risponde all'esperto che ha davanti in quel
  momento, e contro un esperto fermo la scelta migliore è quella: ripetere il
  quadro che l'esperto ritiene più vero. La causa precisa, però, è ancora
  discussa. Una spiegazione attribuisce la colpa al metro con cui il falsario
  misura il proprio errore, che punisce moltissimo un quadro implausibile e
  quasi per niente un soggetto trascurato. Lo stesso collasso si presenta
  tuttavia anche con un metro che punisce severamente i soggetti trascurati, e
  il metro, da solo, non basta a spiegarlo.
- **Mancata convergenza.** È il problema più insidioso, perché dall'esterno non
  sembra un malfunzionamento: il duello procede regolarmente senza arrivare da
  nessuna parte, le immagini cambiano a ogni turno senza peggiorare né
  migliorare, e non arriva mai il momento in cui si può dire «ecco, è finito».
  Succede già nel caso più piccolo che si possa costruire: un solo quadro vero,
  un falsario che sa dipingere un unico quadro e può soltanto spostarlo più a
  destra o più a sinistra, e un esperto con un unico criterio, «più a destra è
  più falso» oppure il contrario. Quando il falsario sta a destra del quadro
  vero, l'esperto impara a sospettare della destra e il falsario si sposta a
  sinistra; ma quando arriva al quadro vero quel sospetto è al massimo, e lo
  spinge oltre. Solo allora l'esperto comincia a cambiare criterio, e mentre lo
  cambia il falsario si allontana ancora dall'altra parte, finché il criterio
  si rovescia e lo rimanda indietro. I due si girano attorno come due
  ballerini, senza avvicinarsi mai. Chi addestra sceglie la lunghezza dei passi
  prima di cominciare: con passi corti il giro resta lo stesso, con passi
  troppo lunghi si allarga. Il rimedio è una multa all'esperto quando il suo
  giudizio sul quadro vero cambia bruscamente da un punto all'altro: con la
  multa, e con passi abbastanza corti, il giro si stringe e i due si fermano
  sul quadro vero.

`````

`````{tab} Superiore

- **Instabilità.** Ottimizzare simultaneamente un gioco minimax non equivale a
  minimizzare una singola funzione: la dinamica può divergere o entrare in
  cicli limite. Se $D$ diventa troppo accurato si ha $D(G(\mathbf{z}))\to 0$, e
  con l'obiettivo minimax originale questo annulla i gradienti verso $G$
  (*vanishing gradients*). La non-saturating loss evita l'annullamento, ma con
  un discriminatore quasi ottimo produce aggiornamenti instabili e ad alta
  varianza {cite}`arjovsky2017towards`. Se invece $D$ è troppo debole, non
  fornisce un segnale utile.

  Che $D$ diventi "troppo accurato" non è un semplice problema di dosaggio, e
  capirlo cambia il rimedio. Arjovsky e Bottou mostrano che $p_G$, essendo
  l'immagine di uno spazio di rumore a poche decine o centinaia di dimensioni,
  è concentrata su una varietà di dimensione bassa immersa nello spazio dei
  dati: con $\mathbf{z} \in \mathbb{R}^{100}$ e immagini $1024\times1024$ a
  colori, il supporto di $p_G$ ha dimensione al più $100$ dentro
  $\mathbb{R}^{3\,145\,728}$. Supponiamo che anche $p_{\text{dati}}$ stia su
  una varietà di dimensione bassa. È l’ipotesi della varietà, che Arjovsky e
  Bottou assumono senza dimostrarla, e che chiede ai dati di trovarsi sulla
  varietà, non soltanto vicino a essa. In questo caso due varietà di questo
  tipo, salvo allineamenti perfetti, hanno supporti quasi certamente disgiunti,
  o che si intersecano in un insieme di misura nulla. [Su supporti disgiunti
  esiste un discriminatore perfetto, e la $\mathrm{JSD}$ vale $\log 2$
  qualunque sia la distanza fra le due distribuzioni]{.pt-matita}. Il gradiente
  è nullo, non soltanto piccolo, e resta nullo mentre $G$ si avvicina. Si
  chiude così il cerchio con le ipotesi del teorema: il calcolo che dava
  $2\,\mathrm{JSD}$ presupponeva due densità, e un generatore reale non ne ha
  una. La caratterizzazione dell'ottimo resta vera, ma vale in un mondo diverso
  da quello dell'addestramento. Alternare meglio i turni non risolve il
  problema, ed è da qui che nasce l'idea di cambiare misura, cioè la
  Wasserstein GAN.
- **Mode collapse.** $G$ manda molti $\mathbf{z}$ diversi su una stessa uscita
  $\tilde{\mathbf{x}}$, e $p_G$ collassa su poche mode di $p_{\text{dati}}$. Il
  fenomeno sembra un paradosso, visto che l'obiettivo ideale ha minimo solo in
  $p_G = p_{\text{dati}}$ e che la $\mathrm{JSD}$ penalizza le mode mancanti. La
  spiegazione è che l'addestramento non sta ottimizzando quell'obiettivo, per
  due ragioni. La prima è l'ordine dei quantificatori
  {cite}`goodfellow2016nips`: la soluzione di $\max_D \min_G$ è il generatore
  che manda ogni $\mathbf{z}$ sul punto che $D$ ritiene più reale, e la discesa
  alternata non privilegia $\min_G \max_D$ rispetto all'ordine inverso. La
  seconda è la loss non-saturating: il gradiente che $G$ riceve da un $D$
  ottimo è quello di $\mathrm{KL}(p_G \,\|\, p_{\text{dati}}) -
  2\,\mathrm{JSD}$, e quella KL assegna un costo enorme a un campione
  implausibile ($p_G > 0$ dove $p_{\text{dati}} \approx 0$) e un costo che
  tende a zero a una moda abbandonata ($p_{\text{dati}} > 0$ dove $p_G \approx
  0$).

  Arjovsky e Bottou {cite}`arjovsky2017towards` ne ricavano una spiegazione del
  collasso; ma è un'interpretazione e non una dimostrazione, e il tutorial di
  Goodfellow la contesta sulla base di due fatti. Il primo è che le GAN
  addestrate a massima verosimiglianza, cioè a minimizzare la KL diretta, che
  penalizza le mode abbandonate, producono campioni altrettanto nitidi e
  scelgono altrettanto poche mode. Il secondo è che il generatore sceglie
  spesso meno mode di quante la sua capacità gli permetterebbe, mentre la KL
  rovesciata preferisce coprirne quante più può. Goodfellow ne conclude che il
  collasso dipende da un difetto della procedura di addestramento più che dalla
  divergenza minimizzata. La causa precisa resta una questione aperta.
- **Mancata convergenza.** La discesa del gradiente non garantisce di
  raggiungere l'equilibrio di Nash del gioco, e per mostrarlo basta un
  controesempio con due soli parametri. Nella *Dirac-GAN* di Mescheder, Geiger
  e Nowozin {cite}`mescheder2018which` i dati sono un solo punto,
  $p_{\text{dati}} = \delta_0$, il generatore ne produce uno solo, $p_G =
  \delta_\theta$, e il discriminatore ha il logit lineare $s(x) = \psi x$.
  Nella forma degli autori la funzione di valore è $V(\theta,\psi) =
  f(\psi\theta) + f(0)$, con $f(t) = -\log(1+e^{-t})$, e $D$ la massimizza
  mentre $G$ la minimizza. Il campo dei gradienti $v(\theta,\psi) = \big(-\psi
  f'(\psi\theta),\ \theta f'(\psi\theta)\big)$ ha l'unico equilibrio in
  $(0,0)$, dove lo jacobiano ha autovalori $\pm i\,f'(0) = \pm i/2$, sull'asse
  immaginario.

  In tempo continuo le traiettorie conservano $\theta^2 + \psi^2$, cioè girano
  attorno all'equilibrio senza avvicinarsi. Con la discesa simultanea la norma
  degli iterati cresce a ogni passo, per qualunque learning rate. Con la
  discesa alternata gli autovalori dell'aggiornamento stanno sul cerchio
  unitario finché il passo è piccolo e ne escono quando è grande, e gli autori
  osservano che la dinamica oscilla in cicli stabili.

  La penalità $R_1 = \tfrac{\gamma}{2}\,\mathbb{E}_{\mathbf{x}\sim
  p_{\text{dati}}} \lVert\nabla_{\mathbf{x}} s(\mathbf{x})\rVert^2$, calcolata
  sul gradiente del discriminatore nei soli dati reali, in questo caso vale
  $\tfrac{\gamma}{2}\psi^2$ e sposta gli autovalori in $-\tfrac{\gamma}{2} \pm
  \sqrt{\gamma^2/4 - f'(0)^2}$, che hanno parte reale negativa per ogni
  $\gamma > 0$: con passi abbastanza piccoli le due discese convergono. Gli
  autori estendono il risultato alla convergenza locale di una GAN generale
  regolarizzata con $R_1$, sotto alcune ipotesi sull'equilibrio (fra cui $p_G =
  p_{\text{dati}}$ e un logit nullo attorno al supporto dei dati). È la
  penalità usata da StyleGAN, con $\gamma = 10$, e da StyleGAN2.

`````

## La loss non dice niente: come si misura una GAN

Come si capisce se l'addestramento di una GAN sta funzionando?

Per una rete addestrata nel modo consueto la risposta è nota: si guarda la loss
su un insieme di esempi tenuti da parte apposta, e se scende l'addestramento
procede bene. Per una GAN questo criterio non vale, per una ragione
strutturale: le due loss non misurano la qualità, ma quale delle due reti sta
vincendo in quel momento. Se la loss del generatore scende, ad esempio, può
voler dire che il generatore produce dati migliori, oppure soltanto che il
discriminatore si è indebolito. All'equilibrio teorico, quando i falsi sono
perfetti, il discriminatore risponde a caso, e le loss si stabilizzano su
valori che non distinguono un capolavoro da un disastro.

Nemmeno guardare le immagini a occhio è una soluzione. Con le quantità in gioco
non si può fare, perché nessuno esamina una per una cinquantamila immagini, e
soprattutto l'occhio non vede il mode collapse: mille immagini bellissime e
tutte uguali, guardate una alla volta, sembrano un successo.

Quanto detto si può verificare: si prende lo stesso ciclo di addestramento,
riga per riga, e gli si assegna un compito molto piccolo di cui si conosce la
risposta, cioè generare punti del piano distribuiti come una mistura di otto
gaussiane, disposte in cerchio e ben separate. Così si può contare quante
gaussiane il generatore ha imparato, e quanti dei suoi punti cadono vicino a
esse.

`````{tab} Elementare

Al posto delle immagini ci sono dei punti su un foglio: quattromila, raccolti
in otto mucchietti disposti in cerchio, come le ore di un orologio che ne
avesse otto. Ogni mucchietto è stretto: i suoi punti cadono quasi tutti entro
$0{,}15$ dal proprio centro, mentre fra un centro e il successivo ci sono circa
$1{,}5$. Ne risultano otto isolotti ben separati, che si contano a occhio anche
da lontano. Il falsario deve imparare a produrre punti che sembrino provenire
da lì, partendo da *due* soli numeri estratti a sorte.

Un compito di questo tipo permette di contare cose che su un volto non si
potrebbero contare. Si fa generare al falsario una grande quantità di punti, e
si guardano due cose: quanti di quei punti sono a segno, cioè cadono dentro un
isolotto, e quanti isolotti il falsario ha imparato. Un isolotto si considera
coperto se ci finisce almeno l'uno per cento dei punti del falsario. È una
soglia larga, perché un falsario che avesse imparato bene tutti e otto gli
isolotti metterebbe in ciascuno un ottavo dei punti, il dodici e mezzo per
cento: un isolotto non coperto, quindi, è stato abbandonato, e non soltanto
coperto male. Le correzioni sono piccole, perché è così che si tiene sotto
controllo l'instabilità. L'esperimento si ripete quattro volte, cambiando
soltanto il numero da cui parte l'estrazione casuale.

`````

`````{tab} Superiore

I dati sono $4000$ campioni di

$$
p_{\text{dati}} = \frac{1}{8}\sum_{k=0}^{7}
\mathcal{N}\big(\boldsymbol{\mu}_k,\ 0{,}05^2\,\mathbf{I}\big),
\qquad
\boldsymbol{\mu}_k = 2\,\big(\cos\tfrac{k\pi}{4},\ \sin\tfrac{k\pi}{4}\big),
$$

e due medie adiacenti distano $4\sin\tfrac{\pi}{8} \approx 1{,}53$, una
trentina di deviazioni standard. Un punto generato è *a segno* se dista meno di
$0{,}15$ (tre deviazioni standard) dalla media più vicina. Per una gaussiana
isotropa nel piano la distanza dalla media segue una legge di Rayleigh, e la
frazione di punti entro tre deviazioni standard è $1 - e^{-9/2} \approx
98{,}9\%$: è la quota a segno di un generatore perfetto. Una moda è *coperta* se
almeno l’$1\%$ dei punti generati è a segno attorno alla sua media, contro il
$12{,}5\%$ di una copertura uniforme.

$G$ e $D$ sono percettroni con due strati nascosti da $128$ unità e attivazioni
LeakyReLU, $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$,
l'ottimizzatore è Adam con learning rate $2\cdot10^{-4}$ su minibatch da $256$,
le epoche sono $400$, la loss di $G$ è quella non saturante e i semi vanno da
$0$ a $3$.

Con $\mathbf{z}$ gaussiano e $G$ continuo, l'immagine di $G$ è connessa: per
coprire otto mode lontane il generatore deve passare per i corridoi fra una moda
e l'altra, dove $p_{\text{dati}}$ ha massa trascurabile ma non nulla, e una
rete piccola vi lascia di solito più punti del dovuto. Il $98{,}9\%$ è la quota
del generatore perfetto, e non un limite superiore: lo supera un generatore che
concentra i punti attorno alle medie più di quanto facciano i dati.

`````

```{code-block} python
:class: pt-lento

# pt-lento: quattro addestramenti da 400 epoche, circa un minuto su CPU
import math
import torch
from torch import nn

torch.set_num_threads(1)
angoli = torch.arange(8) * 2 * math.pi / 8
centri = torch.stack([2 * torch.cos(angoli), 2 * torch.sin(angoli)], 1)


def rete(ingressi, uscite):
    return nn.Sequential(nn.Linear(ingressi, 128), nn.LeakyReLU(0.2),
                         nn.Linear(128, 128), nn.LeakyReLU(0.2),
                         nn.Linear(128, uscite))


def giudica(G):
    """Mucchietti coperti (almeno l'1% dei punti) e quota di punti a segno."""
    with torch.no_grad():
        distanze = torch.cdist(G(torch.randn(5000, 2)), centri).min(1)
    a_segno = distanze.values < 0.15
    coperti = sum(bool((a_segno & (distanze.indices == k)).float().mean() >= 0.01)
                  for k in range(8))
    return coperti, a_segno.float().mean().item()


criterio = nn.BCEWithLogitsLoss()
for seme in range(4):
    torch.manual_seed(seme)
    dati = centri[torch.randint(0, 8, (4000,))] + 0.05 * torch.randn(4000, 2)
    G, D = rete(2, 2), rete(2, 1)
    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4)
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4)
    for epoca in range(400):
        somme = [0.0, 0.0]
        for batch_reale in dati[torch.randperm(4000)].split(256):
            n = batch_reale.size(0)
            uni, zeri = torch.ones(n, 1), torch.zeros(n, 1)
            falsi = G(torch.randn(n, 2)).detach()
            loss_D = criterio(D(batch_reale), uni) + criterio(D(falsi), zeri)
            opt_D.zero_grad(); loss_D.backward(); opt_D.step()
            loss_G = criterio(D(G(torch.randn(n, 2))), uni)
            opt_G.zero_grad(); loss_G.backward(); opt_G.step()
            somme[0] += loss_D.item() * n; somme[1] += loss_G.item() * n
        if epoca in (0, 399):
            coperti, quota = giudica(G)
            print(f"seme {seme}, epoca {epoca + 1:>3}: "
                  f"loss_D {somme[0] / 4000:.2f}  "
                  f"loss_G {somme[1] / 4000:.2f}  coperti {coperti}/8  "
                  f"a segno {quota:.0%}")
```

```text
seme 0, epoca   1: loss_D 1.30  loss_G 0.70  coperti 0/8  a segno 0%
seme 0, epoca 400: loss_D 1.26  loss_G 0.92  coperti 8/8  a segno 77%
seme 1, epoca   1: loss_D 1.32  loss_G 0.72  coperti 0/8  a segno 0%
seme 1, epoca 400: loss_D 1.29  loss_G 0.91  coperti 8/8  a segno 78%
seme 2, epoca   1: loss_D 1.31  loss_G 0.70  coperti 0/8  a segno 0%
seme 2, epoca 400: loss_D 1.31  loss_G 0.84  coperti 8/8  a segno 82%
seme 3, epoca   1: loss_D 1.33  loss_G 0.73  coperti 0/8  a segno 0%
seme 3, epoca 400: loss_D 1.25  loss_G 0.94  coperti 8/8  a segno 76%
```

`````{tab} Elementare

La misura dell'errore, che nel programma si chiama loss, ha un valore di
riferimento. Se l'esperto non sapesse distinguere niente e rispondesse «metà e
metà» a qualunque punto, l'errore del falsario varrebbe $0{,}69$, quello di
chi tira a indovinare, e l'errore dell'esperto il doppio, $1{,}39$, perché
l'esperto viene giudicato due volte, su un punto vero e su uno falso.

Dopo la prima epoca, cioè dopo il primo passaggio su tutti i punti, il falsario
non ha imparato niente (nessun isolotto coperto, nessun punto a segno), eppure
il suo errore è basso, fra $0{,}70$ e $0{,}73$, vicino al valore di
riferimento. Non è il segno di una parità raggiunta: all'inizio anche l'esperto
non sa ancora niente, e risponde più o meno a caso. Dopo quattrocento epoche,
in tutti e quattro gli addestramenti il falsario copre gli otto isolotti, e il
suo errore è più alto, fra $0{,}84$ e $0{,}94$, perché nel frattempo l'esperto
è diventato più bravo di quando rispondeva a caso. Chi scegliesse il falsario
con l'errore più basso sceglierebbe quello della prima epoca, che non sa fare
niente.

Dall'errore del falsario si ricava anche un minimo garantito per la fiducia con
cui, in media, l'esperto crede veri i suoi falsi: almeno il quarantatré per
cento con un errore di $0{,}84$, almeno il trentanove con $0{,}94$.
Confrontando i quattro addestramenti, l'errore più basso ($0{,}84$) corrisponde
al falsario che fa più centri (l’$82\%$), e il più alto ($0{,}94$) a quello che
ne fa meno (il $76\%$). Quattro prove però sono poche per ricavarne una regola,
e due di esse sono quasi alla pari. Soprattutto, nessuno di questi errori dice
quanto manca al traguardo: un falsario perfetto farebbe centro quasi sempre,
mentre qui si è attorno a otto volte su dieci.

`````

`````{tab} Superiore

Le loss sono espresse in nat. Un discriminatore che rispondesse $\tfrac12$ a
ogni ingresso avrebbe una perdita di $\ln 2 \approx 0{,}693$ per decisione:
$\mathcal{L}_D = 2\ln 2 \approx 1{,}386$, con un termine sui campioni reali e
uno sui generati, e $\mathcal{L}_G = \ln 2$. Dalla loss del generatore si
ricava un limite inferiore per la grandezza che interessa, quanto $D$ crede
veri i falsi. Per la disuguaglianza di Jensen $\mathcal{L}_G = \mathbb{E}[-\log
D(G(\mathbf{z}))] \ge -\log \mathbb{E}[D(G(\mathbf{z}))]$, quindi
$\mathbb{E}[D(G(\mathbf{z}))] \ge e^{-\mathcal{L}_G}$, cioè almeno $0{,}43$ con
$\mathcal{L}_G = 0{,}84$ e almeno $0{,}39$ con $0{,}94$.

In ciascun addestramento $\mathcal{L}_G$ è più alta all'ultima epoca che alla
prima, mentre le mode coperte passano da $0$ a $8$. Alla prima epoca $D$ è
vicino a una costante, e per questo $\mathcal{L}_G$ sta attorno a $\ln 2$, non
perché si sia raggiunta una parità. La loss misura la posizione relativa dei
due giocatori, e un arresto sul minimo di $\mathcal{L}_G$ sceglierebbe il
generatore peggiore.

Confrontando gli addestramenti, l'ordine delle quattro $\mathcal{L}_G$ finali è
l'inverso di quello delle quote a segno. Con quattro punti, però, un ordine
perfetto ha probabilità $1/4! \approx 4\%$ anche in assenza di qualunque
relazione, e due dei valori distano $0{,}01$ di loss e un punto di quota. Il
risultato basta a sospettare una tendenza, non a usare $\mathcal{L}_G$ per
confrontare la qualità di due addestramenti. Su un'altra macchina, poi, le
cifre possono cambiare: un processore diverso somma in un altro ordine, e in un
addestramento avversario un ultimo bit diverso porta la traiettoria altrove,
come farebbe un seme nuovo. Nessuna delle loss, infine, dice quanto manca
all'obiettivo: i quattro generatori sono attorno all’$80\%$ di punti a segno,
contro il $98{,}9\%$ di quello perfetto.

`````

Resta da dire che cosa l'esperimento *non* mostra. Il collasso vero e proprio,
in cui il generatore si chiude su una o due gaussiane, non si presenta con
queste reti piccole e con otto gaussiane ben separate: in tutte e quattro le
prove sono coperte tutte e otto. È il guasto più temuto delle GAN, e per
osservarlo servono compiti più difficili. L'esperimento mostra invece un'altra
cosa: [dentro un addestramento le loss non misurano la qualità, ma quale delle
due reti sta vincendo in quel momento]{.pt-matita}, e nessuna dice quanto si è
lontani dall'obiettivo.

Serve quindi una misura che giudichi un insieme di immagini invece di una sola,
cioè la loro *distribuzione*: come le immagini si ripartiscono fra i vari tipi
possibili, quanti gatti e quanti cani e in quali pose, e non soltanto se
ciascuna, presa da sola, è riuscita bene. La strada che si è affermata è
indiretta: usare come strumento di misura una rete già addestrata su ImageNet a
riconoscere immagini, storicamente Inception.

`````{tab} Elementare

Il primo tentativo, l’**Inception Score**, pone due domande a un giudice
esterno che sa riconoscere gli oggetti. Il giudice è un personaggio nuovo,
diverso dall'esperto d'arte del duello: è una rete addestrata altrove a
riconoscere cani, automobili e divani, che non ha niente a che fare con la
nostra partita e non ha alcun interesse a farla finire in un modo o nell'altro.
Il falsario e l'esperto restano dove sono, e il giudice arriva a partita
conclusa per esaminare i risultati.

La prima domanda riguarda una singola immagine generata: il giudice deve saper
dire con sicurezza che cosa rappresenta («questo è un cane», non «forse un
cane, forse un divano»), e se esita, l'immagine è informe. La seconda riguarda
tutte le immagini generate insieme: il giudice deve trovarci soggetti diversi,
e se sono tutti cani c'è mode collapse. Un punteggio alto significa immagini
nitide e varie.

Il difetto di questa misura è evidente: le immagini vere non vi entrano mai. Un
generatore potrebbe produrre immagini di molti tipi, che il giudice riconosce
con sicurezza e che pure non somigliano a nessuna immagine vera, e ottenere
comunque un punteggio alto.

Il **FID** corregge proprio questo difetto, e parte da un'osservazione sul modo
in cui lavora il giudice. Una rete che riconosce oggetti non passa
dall'immagine al nome in un solo passo: ci arriva per gradini, e a ogni gradino
l'immagine diventa una lista di numeri più corta e più riassuntiva della
precedente (prima i contorni, poi le parti, poi gli oggetti). L'ultima lista
prima del nome descrive l'immagine senza ancora nominarla, ed è quella che
interessa: invece di chiedere al giudice come si chiama l'oggetto, si guarda
dentro il giudice e si prendono quei numeri.

Con quei numeri si può disegnare una nuvola. Immagina che siano soltanto due:
allora ogni immagine diventa un punto su un foglio, come una città su una
cartina, e mille immagini diventano mille punti. Immagini che si somigliano
finiscono vicine, immagini diverse finiscono lontane, e l'insieme dei punti
forma una macchia con una sua posizione e una sua forma: la **nuvola**. In
realtà i numeri sono più di due (duemila e passa), quindi il foglio non si può
disegnare, ma i calcoli si fanno lo stesso e la nuvola esiste.

Si costruiscono due nuvole, una per le immagini vere e una per quelle generate.
Se le due nuvole si sovrappongono, il generatore ha imparato; se stanno in due
posti diversi, non ha imparato; e se la nuvola generata è molto più stretta
dell'altra, il generatore ripete poche cose. Il FID è la distanza fra le due
nuvole, e più è basso, meglio è. Le tre lettere stanno per *Fréchet Inception
Distance*: Inception è il nome del giudice, la distanza è quella fra le due
nuvole, e Fréchet è il matematico che ha definito il modo di misurarla.

Il punteggio ha però un limite: di ciascuna nuvola il calcolo guarda soltanto
dove sta il centro e quanto è larga.
Due arcipelaghi possono avere lo stesso centro e la stessa larghezza ed essere
fatti in modo diverso: il primo ha due isole lontane, il secondo un'unica
macchia uniforme che copre la zona di tutte e due. Per il calcolo i due
arcipelaghi sono la stessa cosa, mentre in realtà sono molto diversi: il
secondo ha perso i due gruppi e ha riempito il vuoto che li separava. Un
generatore che confonde la varietà dei soggetti in una massa indistinta, invece
di riprodurne i gruppi, può quindi ottenere un ottimo punteggio.

`````

`````{tab} Superiore

L’**Inception Score** {cite}`salimans2016improved` riunisce in un'unica
quantità la nitidezza dei singoli campioni e la varietà dell'insieme:

$$
\text{IS} = \exp\Big( \mathbb{E}_{\mathbf{x} \sim p_G}\big[\, \mathrm{KL}
\big( p(y \mid \mathbf{x})\,\|\,p(y) \big) \,\big] \Big),
$$

dove $p(y\mid \mathbf{x})$ è la distribuzione sulle classi che il
classificatore assegna al campione $\mathbf{x}$, e $p(y) =
\mathbb{E}_{\mathbf{x}\sim p_G}[p(y\mid \mathbf{x})]$ è la marginale
sull'intero insieme generato. La divergenza KL è grande quando la prima è
concentrata (campione riconoscibile) e la seconda è piatta (insieme vario).
L'argomento dell'esponenziale è l'informazione mutua fra il campione e la
classe sotto $p_G$, che è compresa fra $0$ e $\log K$, con $K$ il numero di
classi; quindi $1 \le \text{IS} \le K$ ($K = 1000$ per ImageNet). Valori più
alti sono migliori, e $K$ si raggiunge solo con campioni riconosciuti senza
esitazione e classi equiprobabili. L'indice si valuta tipicamente su decine di
migliaia di campioni. I suoi limiti sono noti: non usa mai $p_{\text{dati}}$,
non vede la varietà *dentro* una classe, e dipende dalle mille classi di
ImageNet, il che lo rende poco sensato fuori dalle immagini naturali.

La **Fréchet Inception Distance** {cite}`heusel2017gans` abbandona le classi e
lavora sulle attivazioni di uno strato intermedio, il vettore da $2048$
componenti prodotto dal *pooling* finale di Inception. Le due popolazioni di
attivazioni, reali e generate, si approssimano con due gaussiane
$\mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ e
$\mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$, e si misura la
distanza di Fréchet fra le due. Per due gaussiane questa distanza ha forma
chiusa {cite}`dowson1982frechet` ed è il quadrato della distanza di Wasserstein
$W_2$:

$$
\text{FID} = \lVert \boldsymbol{\mu}_r - \boldsymbol{\mu}_g \rVert_2^2
+ \operatorname{Tr}\!\Big( \boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g
- 2\big(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\big)^{1/2} \Big).
$$

Valori più bassi sono migliori. Il primo termine confronta le medie delle due
gaussiane, il secondo le loro covarianze, che descrivono la forma delle due
popolazioni. È il secondo termine a penalizzare il collasso *di varianza*: un
generatore che ripete sempre la stessa uscita ha covarianza nulla, e il secondo
termine vale $\operatorname{Tr}(\boldsymbol{\Sigma}_r)$ anche se la media è
corretta. La radice di matrice ha un costo $O(d^3)$ con $d = 2048$, e il
prodotto $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ non è simmetrico: le
implementazioni ne calcolano la radice con un algoritmo generale e scartano la
piccola parte immaginaria che gli errori numerici vi lasciano.

Il FID cresce con il degrado di immagini perturbate (rumore, sfocatura,
rettangoli neri) in modo più coerente dell'IS {cite}`heusel2017gans`, ed è
stato per anni lo standard di fatto. Dal 2023 se ne contestano però anche la
scelta di Inception e l'ipotesi gaussiana, e si propongono alternative come la
distanza di Fréchet calcolata su feature DINOv2 {cite}`stein2023exposing` o la
CMMD, una discrepanza fra feature CLIP che non assume alcuna gaussiana
{cite}`jayasumana2024rethinking`.

Nel confronto fra due FID ci sono quattro avvertenze da tenere presenti. La
prima è che il FID è distorto verso l'alto con pochi campioni, quindi due
valori calcolati su numerosità diverse non sono confrontabili. La seconda è che
dipende dai dettagli implementativi (come si ridimensionano le immagini, quale
versione di Inception, quale interpolazione), al punto che i valori presi da
articoli diversi vanno trattati con prudenza. La terza è che resta un giudizio
dato da un classificatore addestrato su fotografie: su volti, radiografie o
disegni misura qualcosa, ma non del tutto ciò che dichiara di misurare.

La quarta avvertenza, che è anche il limite principale, è che il FID vede solo
i primi due momenti. Approssimare due popolazioni di attivazioni con due
gaussiane significa non poterle distinguere quando hanno la stessa media e la
stessa covarianza, per quanto diverse siano. Lo mostra bene un esempio
costruito apposta, in una dimensione sola. I dati reali sono la mistura in
parti uguali di $\mathcal{N}(-3,\,1)$ e $\mathcal{N}(+3,\,1)$; il generatore
emette la sola $\mathcal{N}(0,\,10)$, di varianza $10 = 1 + 3^2$ (il secondo
argomento è la varianza, non la deviazione standard), che ha esattamente la
media e la varianza di quella mistura. Per costruzione il FID fra le due
distribuzioni è zero, e su un campione finito resta indistinguibile da zero:

```python
import numpy as np

rng = np.random.default_rng(0)
m = 50_000
# i dati reali: metà da N(-3, 1) e metà da N(+3, 1)
reali = rng.normal(0, 1, m) + rng.choice([-3.0, 3.0], m)
# il generatore: una gaussiana sola, con la stessa media e la stessa varianza
generati = rng.normal(0, np.sqrt(10), m)


def fid_1d(a, b):
    """Il FID in una dimensione: medie e varianze invece di matrici."""
    va, vb = a.var(), b.var()
    return (a.mean() - b.mean()) ** 2 + va + vb - 2 * np.sqrt(va * vb)


print(f"media e varianza, reali:    {reali.mean():+.3f}  "
      f"{reali.var():.2f}")
print(f"media e varianza, generati: {generati.mean():+.3f}  "
      f"{generati.var():.2f}")
print(f"FID: {fid_1d(reali, generati):.1e}")
print(f"nella fascia |x| < 1: reali {np.mean(np.abs(reali) < 1):.1%}, "
      f"generati {np.mean(np.abs(generati) < 1):.1%}")
```

```text
media e varianza, reali:    +0.006  10.02
media e varianza, generati: -0.002  10.07
FID: 1.1e-04
nella fascia |x| < 1: reali 2.3%, generati 24.7%
```

Il FID vale un decimillesimo, eppure quel generatore ha perso l'intera
struttura a due mode e riempie di campioni la regione che le separa: nella
fascia $|x| < 1$ cade un quarto delle sue uscite, contro il $2{,}3\%$ dei dati
reali. Il termine sulle covarianze smaschera il collasso su un punto, ma non la
perdita di mode a momenti invariati.

La letteratura ha risposto separando in due misure ciò che il FID fonde in un
solo numero {cite}`sajjadi2018assessing`. Nella versione che si è affermata
{cite}`kynkaanniemi2019improved` la precisione è la frazione dei campioni
generati che cade nel supporto stimato dei dati, e il richiamo è la frazione
dei dati che cade nel supporto stimato dei campioni generati. Un generatore che
abbandona un soggetto perde richiamo, uno che produce immagini sporche perde
precisione. Queste misure guardano il supporto, e non quanta massa vi sta
sopra: nel controesempio della mistura, dove i due supporti coincidono, nemmeno
loro vedono la differenza. Per la distorsione con pochi campioni esiste invece
il KID {cite}`binkowski2018demystifying`, uno stimatore non distorto della
discrepanza fra le due popolazioni di attivazioni.

`````

Entrambe le misure giudicano un insieme di immagini. L'Inception Score guarda
soltanto l'insieme generato, ed è questo il suo limite; il FID lo confronta con
l'insieme delle immagini vere. Per una foto sola non esiste né l'uno né
l'altro, e questo è coerente con ciò che una GAN cerca di fare, cioè avvicinare
l'insieme delle immagini che genera a quello delle immagini vere. Il FID sarà
anche l'unità di misura con cui, nel
{doc}`capitolo sui modelli di diffusione </ModelliDiffusione/overview>`, la
nuova famiglia di modelli dimostrerà di aver superato le GAN.

## Stabilizzare il duello

Le tecniche per stabilizzare l'addestramento si distinguono per ciò che
modificano: l'architettura delle due reti, la distanza che il gioco minimizza,
oppure le regole dell'addestramento.

L'architettura si modifica dotando le due reti di componenti adatti alle
immagini, invece che a una lista qualunque di numeri: è la scelta delle DCGAN
{cite}`radford2016unsupervised`, descritta per esteso nella {doc}`sezione sulle
evoluzioni </GAN/applicazioni-evoluzioni>`.

La distanza si modifica con la **Wasserstein GAN**
{cite}`arjovsky2017wasserstein`, che al posto della probabilità «è autentico o
no» minimizza la distanza $W_1$ fra $p_G$ e $p_{\text{dati}}$, cioè fra
l'insieme delle immagini generate e quello delle immagini vere. A differenza
della $\mathrm{JSD}$, che vale $\log 2$ per qualunque coppia di supporti
disgiunti, $W_1$ varia con continuità al variare dei parametri di $G$: indica
quanto manca all'obiettivo *e* di quanto ci si è avvicinati con l'ultimo passo,
anche quando i due insiemi sono ancora lontanissimi. È il rimedio al problema
dei supporti che non si toccano, quello in cui un discriminatore perfetto
boccia ogni falso con la stessa sicurezza. Questa distanza è diversa da quella
del FID, e si usa in un altro momento: la si stima durante l'addestramento, e
il generatore cerca di farla diminuire. Il discriminatore, che qui non stima
più una probabilità ma un punteggio non limitato né in alto né in basso, prende
il nome di **critico**.

Il critico, però, deve rispettare un vincolo: fra due immagini vicine, i suoi
due giudizi non possono differire più di quanto differiscano le immagini (in
termini tecnici, deve essere 1-lipschitziano). La WGAN otteneva il vincolo
costringendo ogni peso della rete a restare fra due valori; Gulrajani e
colleghi {cite}`gulrajani2017improved` hanno poi mostrato che in questo modo il
critico si impoverisce, e che i gradienti finiscono per esplodere o per
svanire. Si è affermata la loro idea: invece di limitare i pesi, si penalizzano
i gradienti. Nel *gradient penalty* si aggiunge alla loss del critico un
termine che cresce quando la norma del suo gradiente rispetto all'ingresso si
allontana da uno, per eccesso o per difetto.

`````{tab} Elementare
Il nome inglese della distanza dice come si calcola: *earth mover's distance*,
la fatica del movimento terra. I falsi sono un cumulo di sabbia e i veri un
altro, e la distanza è la quantità di sabbia da spostare moltiplicata per la
strada da percorrere, scegliendo il modo meno faticoso di trasformare un cumulo
nell'altro. Per due cumuli lontani la fatica è grande, e avvicinarne uno di un
metro la riduce di un metro per ogni carriola: per questo la correzione non si
annulla mai, nemmeno quando i cumuli non si toccano. Il critico, cioè l'esperto
di questa versione del duello, stima quella fatica guardando i due cumuli, e
una multa gli impedisce di dare giudizi che cambiano più in fretta di quanto
cambi il quadro.
`````

`````{tab} Superiore
La distanza è la $W_1$ di Wasserstein:

$$
W_1(p_{\text{dati}}, p_G) = \inf_{\gamma \in \Pi(p_{\text{dati}}, p_G)} \mathbb{E}_{(\mathbf{x}, \mathbf{y}) \sim \gamma}\big[\lVert \mathbf{x} - \mathbf{y} \rVert\big]
= \sup_{\lVert f \rVert_L \le 1} \mathbb{E}_{\mathbf{x} \sim p_{\text{dati}}}[f(\mathbf{x})] - \mathbb{E}_{\mathbf{z} \sim p_z}[f(G(\mathbf{z}))],
$$

dove $\Pi$ è l'insieme delle distribuzioni congiunte con marginali
$p_{\text{dati}}$ e $p_G$ (i piani di trasporto), $\lVert f \rVert_L \le 1$
indica le funzioni 1-lipschitziane, cioè quelle con $\lvert f(\mathbf{x}) -
f(\mathbf{y}) \rvert \le \lVert \mathbf{x} - \mathbf{y} \rVert$ per ogni coppia
di punti, e la seconda uguaglianza è la dualità di Kantorovich-Rubinstein.

A differenza della $\mathrm{JSD}$, $W_1$ è continua nei parametri se $G$ lo è,
e quasi ovunque derivabile se $G$ è localmente lipschitziana con costanti
locali di valore atteso finito sotto $p_z$. Per una rete con attivazioni
lipschitziane e un prior con $\mathbb{E}\lVert\mathbf{z}\rVert < \infty$,
gaussiano o uniforme, la condizione è soddisfatta (il teorema suppone che lo
spazio dei dati sia compatto, come $[0,1]^d$ per le immagini). Fra due segmenti
paralleli a distanza $\vartheta$ la distanza di Wasserstein vale
$\lvert\vartheta\rvert$, mentre la $\mathrm{JSD}$ resta $\log 2$ per ogni
$\vartheta \ne 0$ {cite}`arjovsky2017wasserstein`.

Il critico $f_\omega$ approssima l'estremo superiore all'interno di una
famiglia di reti, massimizzando
$\mathbb{E}_{\mathbf{x}}[f_\omega(\mathbf{x})] -
\mathbb{E}_{\mathbf{z}}[f_\omega(G(\mathbf{z}))]$ senza sigmoide né logaritmi,
mentre $G$ minimizza $-\mathbb{E}_{\mathbf{z}}[f_\omega(G(\mathbf{z}))]$ (il
primo termine non dipende da $\theta_G$). Il taglio dei pesi in $[-c, c]$ rende
la famiglia $K$-lipschitziana per qualche $K$, e $W_1$ viene stimata a meno di
quel fattore. WGAN-GP {cite}`gulrajani2017improved` sostituisce il taglio con
la penalità

$$
\lambda\, \mathbb{E}_{\hat{\mathbf{x}}}\big[(\lVert \nabla_{\hat{\mathbf{x}}} f_\omega(\hat{\mathbf{x}}) \rVert_2 - 1)^2\big],
\qquad \hat{\mathbf{x}} = \epsilon\, \mathbf{x} + (1 - \epsilon)\, G(\mathbf{z}),\ \epsilon \sim U[0,1],
$$

con $\lambda = 10$. Il critico ottimo ha gradiente di norma unitaria sui
segmenti che uniscono i campioni accoppiati dal piano di trasporto ottimo. Quel
piano non si conosce, e imporre il vincolo ovunque è intrattabile: la penalità
lo chiede allora lungo segmenti fra un campione vero e uno falso estratti a
caso.

La terza via, la normalizzazione spettrale {cite}`miyato2018spectral`, divide
ogni matrice di pesi per la sua norma spettrale $\lVert\mathbf{W}\rVert_2$, il
massimo valore singolare, stimata con un passo di iterazione di potenza a ogni
aggiornamento. Con attivazioni 1-lipschitziane la costante di Lipschitz della
rete è al più $\prod_l \lVert\mathbf{W}_l\rVert_2$, cioè al più 1. La
normalizzazione non richiede passaggi all'indietro aggiuntivi, e si usa come
stabilizzatore anche per discriminatori che non stimano alcuna $W_1$. Senza
stimare $W_1$ si usa anche un'altra penalità sui gradienti, la $R_1$ della
Dirac-GAN, che spinge verso zero la norma del gradiente del discriminatore sui
soli campioni reali: si accompagna alla loss non saturante, non richiede alcun
vincolo di Lipschitz e compare in StyleGAN e StyleGAN2
{cite}`mescheder2018which`.
`````



Le regole dell'addestramento, infine, si possono cambiare in più modi. Il
*label smoothing* unilaterale {cite}`salimans2016improved` usa come bersaglio
per i campioni reali un valore di poco inferiore a uno, per esempio $0{,}9$
{cite}`goodfellow2016nips`, e lascia a zero quello dei falsi, per evitare che
il discriminatore diventi troppo sicuro di sé.

Il lavoro che propone il *label smoothing* risponde anche a una domanda posta
dal *mode collapse*: perché il discriminatore non si accorge che le uscite del
generatore sono tutte uguali?
Perché giudica ogni campione isolatamente, mentre la ripetizione si vede
soltanto confrontando i campioni fra loro: in ciò che torna a $G$ non c'è
niente che spinga le uscite ad allontanarsi l'una dall'altra. La *minibatch
discrimination* mostra allora al discriminatore, insieme a ogni campione,
alcune statistiche sugli altri campioni del minibatch, in modo che un
generatore che ripete la stessa uscita venga smascherato dalla ripetizione. Si
può anche regolare il rapporto fra il numero di passi del discriminatore e
quello del generatore.

Con la Wasserstein GAN, però, il rapporto fra i passi va regolato nel senso
opposto. Con la loss classica il discriminatore non deve diventare troppo
bravo, altrimenti il suo giudizio si schiaccia sul «falso» e smette di
correggere; con la distanza, invece, bisogna addestrare il critico fino in
fondo *prima* di muovere il generatore. Il numero calcolato dal critico *è* la
distanza fra le due distribuzioni soltanto se il critico è vicino al proprio
ottimo: se è mediocre, la sua risposta non misura niente, e il gradiente che
trasmette al generatore indica una direzione che non porta da nessuna parte.
Per questo si procede a turni sbilanciati: cinque passi del critico per ogni
passo del generatore, nei due lavori che hanno introdotto il metodo
{cite}`arjovsky2017wasserstein,gulrajani2017improved`.

Con la penalità sui gradienti arriva anche un divieto, legato al modo in cui la
penalità è definita. Nelle reti si usa spesso la *batch normalization*, una
tecnica che a ogni passaggio normalizza i valori di un minibatch considerandoli
tutti insieme. Nel critico non si può usare, perché il giudizio su un'immagine
finirebbe per dipendere dalle altre immagini del minibatch, mentre la penalità
è definita per un'immagine alla volta {cite}`gulrajani2017improved`.

[Nessuna di queste tecniche garantisce la convergenza in generale]{.pt-matita}.
I risultati di convergenza locale, come quello della Dirac-GAN con la penalità
$R_1$, valgono per alcune combinazioni di loss e regolarizzazione, e la scelta
dipende ancora in buona parte dal confronto sperimentale su dati e
architetture. Per questo la storia delle GAN è una successione di proposte,
ciascuna delle quali ripara un difetto della precedente, come racconta la
{doc}`sezione sulle evoluzioni </GAN/applicazioni-evoluzioni>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una GAN è un duello fra due reti: il falsario parte da una manciata di numeri
  casuali e ne ricava un dato che sembri autentico, l'esperto esamina un dato e
  dice quanto lo ritiene vero.
- Dall'esperto al falsario non torna il verdetto, ma un elenco lungo quanto il
  quadro, che per ogni puntino dice in che verso spostarlo e con quanta forza.
  Per questo l'esperto deve essere una rete: una persona darebbe lo stesso
  giudizio, ma nessun elenco. La realtà entra nel gioco da un lato solo, perché
  è l'esperto, e mai il falsario, a vedere i quadri autentici e a essere
  corretto su quelli.
- In teoria i due giocano per un punteggio unico, e ciò che giova a uno nuoce
  all'altro. L'equilibrio arriva quando i falsi non si distinguono più dai
  veri, e a quel punto l'esperto può soltanto tirare a indovinare.
- Le due reti si allenano a turni, una alla volta, e l'addestramento è
  difficile. Fra i problemi che si presentano c'è il *mode collapse*: il
  falsario trova un solo quadro che inganna sempre e si limita a rifarlo, e la
  causa precisa è ancora discussa. C'è poi la mancata convergenza: i due si
  girano attorno senza fermarsi, finché una multa all'esperto non stringe il
  giro. Quando l'esperto è troppo bravo, il suo giudizio è così schiacciato sul
  "falso" da non muoversi più, e senza movimento non c'è correzione. Il rimedio
  è chiedere al falsario, nel suo turno, di far passare i propri quadri per
  autentici; la conseguenza sono correzioni più brusche e un duello che non si
  può più descrivere con un unico punteggio.
- Cambiando il modo di misurare, dalla probabilità «quanto lo credo vero» alla
  distanza fra il mucchio dei quadri veri e quello dei falsi, chi giudica
  cambia ruolo e nome: diventa un critico che dà un punteggio senza tetto né
  pavimento. Si capovolge anche il consiglio sull'allenamento: il critico va
  allenato fino in fondo prima di muovere il falsario, cinque suoi turni per
  ogni turno dell'altro, perché soltanto un critico al meglio delle proprie
  possibilità sta misurando qualcosa.
- La loss, cioè la misura dell'errore, non indica la qualità: dice solo chi dei
  due sta vincendo. Si giudica confrontando *insiemi* di immagini, mai
  un'immagine alla volta: con l’Inception Score, che misura nitidezza e varietà
  secondo un giudice esterno ma non guarda mai le immagini vere, e soprattutto
  con il FID, la distanza fra la nuvola delle immagini vere e quella delle
  immagini generate (più è basso, meglio è). Nemmeno il FID però è infallibile:
  vede dove sta la nuvola e quanto è larga, quindi smaschera il falsario che
  ripete sempre lo stesso quadro, ma non quello che perde per strada interi
  soggetti lasciando la nuvola dov'era.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Una GAN è un duello fra due reti: il generatore $G$ trasforma il rumore in
  dati sintetici, il discriminatore $D$ stima la probabilità che un dato sia
  reale.
- Ciò che $D$ restituisce a $G$ è $\partial \mathcal{L}_G / \partial
  \tilde{\mathbf{x}}$, un vettore nello spazio dei dati, e non il verdetto
  scalare; la regola della catena lo compone con $\partial \tilde{\mathbf{x}} /
  \partial \theta_G$. Ne segue un requisito di progetto: $D$ deve essere
  derivabile rispetto al proprio ingresso, altrimenti si interrompe il primo
  fattore. Sui dati discreti manca invece il secondo, perché una sequenza di
  simboli campionati non è derivabile rispetto a $\theta_G$.
- Nella formulazione originale le due reti condividono un'unica funzione di
  valore minimax, che $G$ minimizza e $D$ massimizza; l'obiettivo ideale ha
  minimo in $p_G = p_{\text{dati}}$, e lì il discriminatore ottimo vale
  $D^*(\mathbf{x})=\tfrac12$ sul supporto dei dati. La *caratterizzazione*
  dell'ottimo non è però una garanzia di convergenza: la prova vale nello
  spazio delle densità, mentre l'addestramento si svolge in quello dei
  parametri.
- L'addestramento è alternato e notoriamente instabile. Il *mode collapse* ha
  una causa ancora aperta: la KL rovesciata della loss non saturante ne è una
  spiegazione proposta e contestata. La mancata convergenza si osserva già
  nella Dirac-GAN, dove la discesa del gradiente gira attorno all'equilibrio
  senza raggiungerlo, e con la penalità $R_1$ si ottiene la convergenza locale.
  I gradienti che svaniscono, invece, riguardano l'obiettivo minimax originale:
  la *non-saturating loss* usata nel codice li evita, con il rischio di
  aggiornamenti ad alta varianza quando $D$ è quasi ottimo e di un gioco che
  non è più a somma zero.
- La Wasserstein GAN {cite}`arjovsky2017wasserstein` sostituisce la probabilità
  con una stima della distanza fra $p_G$ e $p_{\text{dati}}$: cade la sigmoide
  finale, $D$ diventa un critico a valori in $\mathbb{R}$ e va portato vicino
  all'ottimo *prima* di ogni passo di $G$ (cinque iterazioni nei due lavori
  originali). La ragione è che quella distanza è definita come estremo
  superiore sulle funzioni 1-lipschitziane, e solo vicino all'ottimo il
  gradiente che $G$ riceve la approssima. Il vincolo di Lipschitz si impone con
  il *weight clipping* nel lavoro originale e con il *gradient penalty*
  {cite}`gulrajani2017improved` nella variante che si è affermata; quest'ultimo
  esclude però la *batch normalization* nel critico, perché la penalità è
  definita campione per campione, mentre la batchnorm accoppia i campioni del
  minibatch.
- La loss non misura la qualità: dice solo chi sta vincendo. Si valuta
  confrontando *distribuzioni*, con l’Inception Score (nitidezza e varietà
  secondo un classificatore, fra $1$ e il numero di classi, più alto è meglio,
  ma senza mai guardare i dati veri) e soprattutto con il FID, la distanza fra
  la nuvola delle attivazioni reali e quella delle attivazioni generate: più
  basso è meglio. Il FID però guarda solo i primi due momenti: il termine sulle
  covarianze smaschera il collasso di varianza, ma non la perdita di mode a
  media e covarianza invariate.
```

`````
