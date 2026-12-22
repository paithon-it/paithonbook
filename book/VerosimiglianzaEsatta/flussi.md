---
titolo_ricerca: "Normalizing flow: il flusso che si inverte"
descrizione: "Come funzionano i normalizing flow: il cambio di variabile per le
  densità, gli strati di accoppiamento, un caso sulle due lune e il costo di
  invertire."
---
# Il flusso che si può invertire

La sezione {doc}`Un pixel alla volta <pixel-per-pixel>` ha ottenuto la
probabilità esatta di un dato scrivendola come prodotto di probabilità
condizionate, un valore alla volta. La stessa probabilità si può ottenere
senza scomporre niente, con il cambio di variabile per le densità.

Invece di descrivere direttamente la distribuzione dei dati, che è molto
complicata, si cerca una funzione invertibile $f$ che porti i dati su una
distribuzione semplice, detta distribuzione di base, di cui si conosce la
densità $p_Z$: di solito una gaussiana standard.

Una $f$ con queste proprietà serve a due scopi. Il primo è assegnare una
densità a un dato $\mathbf{x}$: si calcola $\mathbf{z} = f(\mathbf{x})$, si
valuta $p_Z(\mathbf{z})$ e si corregge il valore per tenere conto di quanto
$f$ ha dilatato o contratto lo spazio attorno a $\mathbf{x}$. Il secondo scopo
è generare: si estrae $\mathbf{z}$ dalla gaussiana e si calcola
$f^{-1}(\mathbf{z})$, che è un dato nuovo. I modelli costruiti in questo modo
si chiamano **flussi normalizzanti** (*normalizing flows*).

La parola «flusso» compare anche nel {doc}`capitolo sui modelli di diffusione
</ModelliDiffusione/overview>`, dove il *flusso rettificato* genera le
immagini. Nella {doc}`sezione sul flow matching
</ModelliDiffusione/flow-matching>` un flusso è la mappa con cui un campo di
velocità trasporta i punti dello spazio. La parentela fra quei flussi e le
trasformazioni invertibili dei flussi normalizzanti è più stretta di quanto il
nome condiviso lasci pensare, e la ricostruisce la sezione {doc}`A che serve
saperlo <a-che-serve>`.

## Il fattore che nessuno si aspetta

Tutta la matematica dei flussi sta in una formula, e per capirla basta il caso
in una dimensione. Sia $z$ una variabile distribuita in modo uniforme fra 0
e 1: la sua densità vale 1 in tutto l'intervallo, e l'area sotto la curva
vale 1, come deve essere per ogni densità.

Densità e probabilità sono due cose diverse: la densità è l'altezza della
curva in un punto, la probabilità è l'area sotto la curva in un tratto.
Consideriamo ora la trasformazione $x = 3z + 1$, che manda l'intervallo
$[0, 1]$ nell'intervallo $[1, 4]$, tre volte più lungo. La probabilità totale
resta la stessa, ma si distribuisce su un tratto più lungo, e quindi la
densità di $x$ vale $1/3$. In altri termini, quando una trasformazione stira
lo spazio, la densità si divide per lo stiramento.

Un flusso fa lo stesso calcolo nel verso opposto, ed è in questo passaggio che
è facile sbagliare. La sua funzione $f$ va dai dati alla base, e la densità
nota è quella del punto d'arrivo, $p_Z$. Nell'esempio il dato è $x$, e la
funzione che lo riporta sulla distribuzione uniforme è $f(x) = (x - 1)/3$, che
contrae lo spazio di un fattore tre. La densità di $x$ è quindi la densità
della base nel punto d'arrivo, cioè 1, moltiplicata per
$\lvert f'(x) \rvert = 1/3$: si ritrova il valore di prima, ma il fattore ora
compare come moltiplicatore.
In generale, per una $f$ invertibile e derivabile con continuità,

$$
p_X(\mathbf{x}) = p_Z\big(f(\mathbf{x})\big)\,
\left\lvert \det \mathbf{J}_f(\mathbf{x}) \right\rvert ,
$$

dove $\mathbf{J}_f$ è la jacobiana di $f$, cioè la matrice delle derivate
parziali $\partial f_i / \partial x_j$. Ciascuna derivata misura di quanto si
sposta una coordinata d'uscita quando una coordinata d'ingresso si sposta di
poco. Il valore assoluto del determinante della jacobiana indica di quante
volte cambia il volume attorno al punto.

Nell'esempio la trasformazione era affine, una moltiplicazione seguita da uno
spostamento, e il fattore era lo stesso in ogni punto. Nel caso generale, al
contrario, dipende dal punto: $f$ può dilatare lo spazio in una direzione e
contrarlo in un'altra, e farlo in modo diverso da un punto all'altro. In ogni
caso il fattore non si può omettere: senza di esso l'area sotto la curva non
vale più uno, e una funzione la cui area non vale uno non è una densità di
probabilità.

Di qui viene il nome della famiglia, anche se l'aggettivo «normalizzante» si
intende in due modi diversi. Danilo Rezende e Shakir Mohamed
{cite}`rezende2015variational`, che hanno reso popolare il nome, definiscono il
flusso come «una densità iniziale semplice trasformata in una più complessa
applicando una successione di trasformazioni invertibili finché non si
raggiunge la complessità desiderata». La loro definizione segue il verso della
generazione, e il nome si spiega con il risultato: grazie al fattore, in fondo
alla catena di trasformazioni si ottiene ancora una densità normalizzata, cioè
una densità la cui area vale uno.

Il principio viene dai lavori di Esteban Tabak e colleghi sulla stima di
densità {cite}`tabak2010density,tabak2013family`, che Rezende e Mohamed citano
quando lo introducono. In quei lavori «normalizzare» vuol dire invece portare i
dati verso la normale, cioè verso la gaussiana: è il verso opposto, quello che
si percorre per calcolare la probabilità.

La parola «flusso», infine, viene dal paragone con un fluido: la nuvola dei dati
non salta da una forma all'altra, ma si sposta un poco alla volta, una
trasformazione dopo l'altra.

Con la distribuzione uniforme il calcolo si fa a mente, mentre su una curva che
non è piatta lo si verifica numericamente. Si prende una gaussiana, la si stira
di un fattore tre e se ne misura la densità contando quanti punti cadono in
ciascun intervallo. La densità misurata si confronta poi con due candidate,
che partono entrambe dalla densità della base nel punto in cui $f$ porta $x$,
cioè in $f(x) = (x - 1)/3$: la prima la moltiplica per il fattore $1/3$, la
seconda no.

```python
import numpy as np

rng = np.random.default_rng(0)


def gauss(v):
    """Densita' della gaussiana standard."""
    return np.exp(-0.5 * v ** 2) / np.sqrt(2 * np.pi)


# z e' la base, una gaussiana standard; il dato x = 3z + 1 la stira di tre
# volte e la sposta.
z = rng.standard_normal(2_000_000)
x = 3 * z + 1

# La densita' di x si misura contando: quanti punti per unita' di lunghezza.
bordi = np.linspace(-14, 16, 301)
larghezza = np.diff(bordi)
centri = (bordi[:-1] + bordi[1:]) / 2
conteggi, _ = np.histogram(x, bins=bordi)
misurata = conteggi / (len(x) * larghezza)

# Le due candidate: la densita' della base in f(x) = (x - 1)/3, con e senza
# il fattore 1/3.
senza = gauss((centri - 1) / 3)
con = senza / 3

print(f"scarto massimo dalla misura, senza il fattore: "
      f"{np.abs(misurata - senza).max():.4f}")
print(f"scarto massimo dalla misura, con il fattore:   "
      f"{np.abs(misurata - con).max():.4f}")
print(f"area sotto la candidata senza il fattore: "
      f"{(senza * larghezza).sum():.3f}")
print(f"area sotto la candidata con il fattore:   "
      f"{(con * larghezza).sum():.3f}")
```

```text
scarto massimo dalla misura, senza il fattore: 0.2663
scarto massimo dalla misura, con il fattore:   0.0017
area sotto la candidata senza il fattore: 3.000
area sotto la candidata con il fattore:   1.000
```

Senza il fattore la candidata ha la forma giusta ma l'altezza sbagliata: si
scosta dalla curva misurata fino a 0,27, e la sua area vale 3. Con il fattore,
invece, lo scarto scende a 0,002, che è il rumore dovuto al conteggio su due
milioni di punti, e l'area vale 1. In definitiva, [è il fattore a fare della
formula una densità]{.pt-matita}.

`````{tab} Elementare

Una grandezza che sta fra 0 e 1, distribuita in modo uniforme, è come un velo
d'acqua alto un centimetro, steso su un tavolo lungo un metro. Ora la si stira:
la si moltiplica per tre e le si aggiunge uno, così che finisce fra 1 e 4.
L'acqua è la stessa, perché non se n'è persa né aggiunta una goccia, ma il
tavolo è diventato tre volte più lungo: per questo l'acqua sta tre volte più
bassa, cioè a un terzo di centimetro.

L'altezza dell'acqua in un punto è la densità. La quantità d'acqua che sta
sopra un tratto di tavolo è la probabilità di quel tratto, e l'acqua di tutto
il tavolo, sommata, fa sempre uno.

Un flusso è una macchina che porta le fotografie su una nuvola di forma
semplice, e fa lo stesso ragionamento nel verso opposto. Conosce l'altezza
dell'acqua sulla nuvola, che è il tavolo d'arrivo, e vuole sapere quella sul
tavolo di partenza, dove stanno le fotografie. Detta a parole, la regola è
questa: *la densità di una fotografia è la densità del punto in cui la
fotografia arriva, moltiplicata per quanto la macchina ha stirato lo spazio lì
attorno*. La parola «moltiplicata» sorprende, ed è lì che sbagliano tutti.

Se la macchina prende un piccolo tratto del tavolo delle fotografie e lo stira
su una zona grande della nuvola, quel piccolo tratto riceve tutta l'acqua della
zona grande e la raccoglie in poco spazio: lì l'acqua è alta, e quelle
fotografie sono probabili. Se invece la macchina schiaccia il tratto in un
puntino, il tratto riceve soltanto l'acqua di un puntino, e le fotografie che vi
stanno sono rare. Nel verso della generazione la macchina lavora all'inverso, e
la regola si capovolge con lei: la densità si divide per lo stiramento, come sul
tavolo allungato.

A misurare di quanto la macchina ha stirato lo spazio è il determinante, già
incontrato nei {doc}`richiami di matematica
</Matematica/determinante-e-volume>`: è il numero che indica di quante volte
una trasformazione cambia l'area di un quadratino, o il volume di un cubetto.
In mille dimensioni il determinante ha lo stesso significato, anche se non c'è
più niente da disegnare.

Il determinante si calcola da una tabella, la jacobiana, che ha una riga per
ogni numero che esce dalla macchina e una colonna per ogni numero che entra.
Ogni casella riporta di quanto si sposta il numero d'uscita della sua riga
quando il numero d'ingresso della sua colonna si sposta di pochissimo. Se la
macchina applica due trasformazioni una dopo l'altra, i loro stiramenti si
moltiplicano: un'area che triplica e poi raddoppia diventa sei volte più
grande.

Rispetto ai richiami c'è però una differenza. Là il quadratino poteva stare in
qualunque punto del foglio e il determinante era sempre lo stesso, perché lo
stiramento era uguale dappertutto. Una macchina che raddrizza le fotografie
schiaccia lo spazio in un punto e lo allarga nel punto accanto: il
determinante va calcolato nel punto che si sta guardando, e cambia se ci si
sposta.

Per addestrare la macchina la si regola finché le fotografie vere, portate
sulla nuvola e corrette per lo stiramento, finiscono dove l'acqua è più alta.

Ci sono poi due cose che una macchina così non può fare. La prima è scartare
dei numeri: se all'andata ne perdesse anche uno solo, al ritorno dovrebbe
inventarlo, e quella che esce non sarebbe più la fotografia che era entrata.
Per questo un flusso restituisce tanti numeri quanti ne ha ricevuti.

La seconda è schiacciare lo spazio fino a zero, anche in un solo punto.
L'elevamento al cubo, per esempio, schiaccia sempre di più man mano che ci si
avvicina allo zero: il tratto fra 0 e 0,1 finisce fra 0 e 0,001, cioè diventa
cento volte più corto, e le fotografie di quel tratto raccolgono soltanto
l'acqua del tratto accorciato. Nello zero lo stiramento vale proprio zero: una
fotografia che cade lì non raccoglie acqua, e per riportarla indietro la
macchina dovrebbe stirare all'infinito.

Il determinante, infine, richiede molti calcoli: con il metodo generale il
numero di operazioni è all'incirca il cubo del numero di righe della tabella.
La tabella ha una riga e una colonna per ogni numero dell'immagine, e una
figurina in bianco e nero di 32 pixel per lato ha già più di mille numeri:
mille per mille per mille fa un miliardo di operazioni, da ripetere per ogni
immagine e a ogni passo dell'addestramento. Su una fotografia vera il calcolo è
del tutto impraticabile.

`````

`````{tab} Superiore

Sia $f: \mathbb{R}^D \to \mathbb{R}^D$ un diffeomorfismo, cioè una funzione
invertibile, di classe $C^1$ e con inversa di classe $C^1$, e sia
$\mathbf{z} = f(\mathbf{x})$. Nella forma logaritmica, che è quella usata in
pratica, il cambio di variabile si scrive

$$
\log p_X(\mathbf{x}) = \log p_Z\big(f(\mathbf{x})\big)
+ \log \left\lvert \det \mathbf{J}_f(\mathbf{x}) \right\rvert ,
\qquad
\big(\mathbf{J}_f\big)_{ij} = \frac{\partial f_i}{\partial x_j} .
$$

Si tratta della formula dei {doc}`richiami su determinante e volume
</Matematica/determinante-e-volume>`, letta nel verso opposto. Nei richiami
$\mathbf{y} = \mathbf{f}(\mathbf{x})$ è l'immagine, e la sua densità si ottiene
dividendo per $\lvert\det\mathbf{J}_{\mathbf{f}}\rvert$; qui si conosce la
densità nel punto d'arrivo $\mathbf{z}$ e si risale a quella nel punto di
partenza, e per questo si moltiplica. Le due formule esprimono la stessa
identità, perché $\mathbf{J}_{f^{-1}}(\mathbf{z}) =
\mathbf{J}_f(\mathbf{x})^{-1}$; scritta nel verso della generazione, la
formula contiene il termine del determinante con il segno cambiato.

Per una $f$ invertibile e di classe $C^1$, l'ipotesi sull'inversa equivale a
richiedere $\det\mathbf{J}_f \neq 0$ in ogni punto. La funzione
$x \mapsto x^3$, ad esempio, viola questa condizione in $0$: lì la densità del
modello si annulla e la jacobiana dell'inversa diverge. Il valore assoluto è
necessario perché il determinante ha un segno, che indica anche se la
trasformazione inverte l'orientamento, mentre alla formula interessa soltanto
il rapporto fra i volumi.

Quando si compongono più trasformazioni i determinanti si moltiplicano e i loro
logaritmi si sommano: per questo in pratica si lavora sempre in scala
logaritmica. Per una successione $f = f_K \circ \dots \circ f_1$ si ha

$$
\log\lvert\det \mathbf{J}_f(\mathbf{x})\rvert
= \sum_{k=1}^{K} \log\lvert\det \mathbf{J}_{f_k}(\mathbf{h}_{k-1})\rvert,
\qquad \mathbf{h}_0 = \mathbf{x}, \quad \mathbf{h}_k = f_k(\mathbf{h}_{k-1}),
$$

dove ogni jacobiana è valutata nel punto su cui opera il passo corrispondente,
e non in $\mathbf{x}$. È la stessa dipendenza dal punto che compare nella
formula per una sola trasformazione, estesa a una composizione.

Il modello si addestra per massima verosimiglianza, cioè minimizzando la
log-verosimiglianza negativa media su $m$ esempi,
$\mathcal{L} = -\frac{1}{m}\sum_{i=1}^{m} \log p_X(\mathbf{x}^{(i)})$. Nel
limite di molti dati questo equivale a minimizzare
$D_{\mathrm{KL}}(p_{\text{dati}}\,\|\,p_X)$, perché le due quantità
differiscono per l'entropia dei dati, che non dipende dai parametri.

Si noti che, con una base gaussiana standard, il latente è definito a meno di
una rotazione o di una riflessione: per $\mathbf{R}$ ortogonale, $\mathbf{R} f$
è un flusso con la stessa verosimiglianza, perché $p_Z$ dipende soltanto dalla
distanza dall'origine e $\lvert\det\mathbf{R}\rvert = 1$. Si ritrova così la
non identificabilità già incontrata nei {doc}`modelli
latenti </ModelliLatenti/il-latente-che-si-usa>`.

Dal cambio di variabile discendono due vincoli, entrambi gravosi. Il primo è
che $f$ deve essere invertibile, e quindi in particolare $D_{\text{ingresso}} =
D_{\text{uscita}}$: un flusso non riduce mai la dimensione. Il secondo riguarda
il costo computazionale: con i metodi generali il determinante di una matrice
$D \times D$ richiede $\mathcal{O}(D^3)$ operazioni, e qui $D$ è il numero di
pixel moltiplicato per il numero di canali. Per un'immagine $32 \times 32$ in
scala di grigi si ha $D = 1024$, e servono $1024^3 \approx 10^9$ operazioni per
ogni immagine e a ogni passo di addestramento. A questo si aggiunge il
gradiente del determinante, che serve anch'esso all'addestramento: il calcolo è
impraticabile.

`````

## Gli strati di accoppiamento

Per superare la difficoltà si cambia impostazione: invece di cercare un modo
rapido di calcolare il determinante di una matrice qualunque, [si costruisce $f$
in modo che la sua jacobiana sia triangolare, e il determinante si legga sulla
diagonale]{.pt-matita}. Il determinante di una matrice triangolare, infatti, è
il prodotto degli elementi sulla diagonale.

La costruzione si chiama **strato di accoppiamento** (*coupling layer*). Le
coordinate, cioè i numeri che compongono l'immagine, si dividono in due gruppi,
$\mathbf{x} = (\mathbf{x}_a, \mathbf{x}_b)$, non necessariamente di uguale
grandezza. Il primo gruppo passa invariato.

Il secondo gruppo viene scalato e traslato coordinata per coordinata: ogni
coordinata è moltiplicata per un numero e poi spostata di un altro. Una rete
che legge il primo gruppo calcola, per ogni coordinata, questi due numeri. Da
uno strato al successivo i due gruppi si scambiano i ruoli, così che ogni
coordinata prima o poi venga trasformata e prima o poi serva a guidare la
trasformazione delle altre.

L'idea risale al 2014, al modello NICE {cite}`dinh2015nice`, nel quale però il
secondo gruppo veniva soltanto traslato, senza essere scalato. Una traslazione
non cambia i volumi, per cui quegli strati non modificavano affatto il fattore,
e a modificarlo restava un solo strato di scala in cima alla pila. La scala,
che fa variare il fattore, arriva con RealNVP {cite}`dinh2017density`, ed è
questa la forma usata dal flusso sulle due lune.

Da questa costruzione discendono tre proprietà. Per tornare indietro non
occorre invertire la rete; il fattore di stiramento si legge direttamente sulle
scale; la rete che calcola scale e traslazioni può essere complicata quanto si
vuole. Per queste ragioni l'accoppiamento è diventato la soluzione più usata
per ottenere un determinante poco costoso da calcolare, anche se non è l'unica:
i flussi autoregressivi e quelli continui sono altre due soluzioni.

`````{tab} Elementare

Una fotografia è una fila di numeri, uno per pixel. La macchina divide la fila
in due parti, qui a metà, e lascia passare la prima così com'è. Una rete
esamina la prima metà e decide, per ogni numero dell'altra, per quanto
moltiplicarlo e di quanto spostarlo. Ad esempio, se per un certo pixel la rete
dice «per 2, più 3», un 4 diventa 11.

Il moltiplicatore non può mai essere zero, perché al ritorno bisognerebbe
dividere per zero. Per questo la rete non sceglie direttamente il
moltiplicatore, ma l'esponente da dare a un numero fisso e positivo: il
moltiplicatore che ne risulta è sempre positivo, e quindi mai zero.

Per tornare indietro non serve capire come ragiona la rete. La prima metà è
arrivata intatta: la si rilegge, si chiedono di nuovo alla rete i suoi due
numeri, che sono gli stessi dell'andata, e si annulla l'operazione. Nell'esempio
11 meno 3 fa 8, diviso 2 fa 4. Per questo la rete non deve saper lavorare al
contrario e può essere complicata quanto si vuole: la macchina si inverte
grazie al modo in cui i pezzi sono montati, non grazie al pezzo che impara.

Il fattore di stiramento, che prima richiedeva un miliardo di operazioni, qui
si ricava subito. Tornando al tavolo e all'acqua, lungo la prima metà il tavolo
non si allarga, perché quei numeri non si muovono, mentre lungo l'altra si
allarga di quanto dice la moltiplicazione. Un pixel moltiplicato per 2 raddoppia
il suo tratto di tavolo, e lo spostamento non allarga niente, come
quando si spinge il tavolo senza cambiarne la lunghezza.

L'acqua si abbassa soltanto a causa delle moltiplicazioni, e il fattore è
quindi il prodotto dei moltiplicatori: un pixel moltiplicato per 2 e un altro
moltiplicato per 3 rendono il tavolo 2 per 3, cioè 6 volte, più grande. I
moltiplicatori sono già pronti, perché li ha appena forniti la rete, per quanto
complicato sia il modo in cui li ha calcolati. Sulla figurina di 32 pixel per
lato basta quindi moltiplicare fra loro cinquecentododici numeri, invece di
fare un miliardo di operazioni.

`````

`````{tab} Superiore

Sia $\mathbf{x} = (\mathbf{x}_a, \mathbf{x}_b)$ la partizione delle coordinate
e siano $\mathbf{s}, \mathbf{t}$ due reti qualsiasi che ricevono in ingresso
$\mathbf{x}_a$, non necessariamente invertibili. Lo strato di accoppiamento e
la sua jacobiana sono

$$
\mathbf{z}_a = \mathbf{x}_a, \qquad
\mathbf{z}_b = \mathbf{x}_b \odot \exp\big(\mathbf{s}(\mathbf{x}_a)\big)
  + \mathbf{t}(\mathbf{x}_a),
\qquad
\mathbf{J} = \begin{pmatrix} \mathbf{I} & \mathbf{0} \\
  \partial \mathbf{z}_b / \partial \mathbf{x}_a
  & \operatorname{diag}\big(\exp \mathbf{s}(\mathbf{x}_a)\big) \end{pmatrix},
$$

dove $\odot$ è il prodotto elemento per elemento e $\mathbf{J}$ è la jacobiana,
triangolare a blocchi. Il blocco in basso a sinistra è l'unico che contiene le
derivate delle reti, e non entra nel determinante, che per una matrice
triangolare a blocchi è il prodotto dei determinanti dei blocchi diagonali; ne
segue che
$\log\lvert\det\mathbf{J}\rvert = \sum_j s_j(\mathbf{x}_a)$. L'inversa,
$\mathbf{x}_b = \big(\mathbf{z}_b - \mathbf{t}(\mathbf{z}_a)\big) \odot
\exp\big(-\mathbf{s}(\mathbf{z}_a)\big)$, ha lo stesso costo della
trasformazione diretta.

RealNVP {cite}`dinh2017density` alterna partizioni a scacchiera e partizioni
per canali. Inoltre, a ogni scala, fa uscire metà delle coordinate direttamente
verso il latente, secondo un'architettura detta *multi-scala*, così che gli
strati più profondi operino su tensori più piccoli.

La scala $\exp(\mathbf{s})$ è sempre positiva, e quindi lo strato è sempre
invertibile, ma non è limitata: su dati reali una $\mathbf{s}$ che cresce senza
controllo può destabilizzare l'addestramento, e per questo le implementazioni
la vincolano. Il codice sulle due lune, ad esempio, la fa passare per una
$\tanh$, che mantiene ogni scala fra $e^{-1}$ ed $e$; l'implementazione di Glow
usa una sigmoide, che consente al volume soltanto di diminuire
{cite}`nalisnick2019do`.

La forma affine, del resto, non è l'unica possibile: le spline
razionali-quadratiche monotone {cite}`durkan2019neural` definiscono
trasformazioni coordinata per coordinata più flessibili, invertibili in forma
chiusa e con la stessa jacobiana triangolare.

Uno strato di accoppiamento appartiene a una famiglia più ampia, quella dei
**flussi autoregressivi** (*autoregressive flows*). Se
ogni coordinata è scalata e traslata in funzione di tutte quelle che la
precedono, $z_i = x_i\,e^{s_i(\mathbf{x}_{<i})} + t_i(\mathbf{x}_{<i})$, la
jacobiana è triangolare e il determinante è ancora il prodotto delle scale.
L'accoppiamento è il caso particolare in cui le coordinate del secondo gruppo
dipendono soltanto da quelle del primo, e non le une dalle altre. Un flusso
autoregressivo è la fattorizzazione di {doc}`un pixel alla volta
<pixel-per-pixel>` riletta come flusso (il MAF di Papamakarios e colleghi
{cite}`papamakarios2017masked`): la valutazione richiede un passaggio, la
generazione ne richiede $D$, quante sono le coordinate.

L'IAF {cite}`kingma2016improved` scambia i due costi, ma solo per i propri
campioni: genera in un passaggio e valuta in un passaggio la densità dei punti
che ha appena generato, di cui conosce già la $\mathbf{z}$, mentre su un dato
qualsiasi richiede $D$ passaggi. Per questo si usa come distribuzione
approssimante nell'inferenza variazionale, dove servono i campioni del
modello e le loro densità, più che come stimatore di densità.

`````

## Un flusso vero, sulle due lune

Un flusso fatto di strati di accoppiamento si può osservare all'opera sulle due
lune, il banco di prova della {doc}`sezione sulle SVM a kernel
</MachineLearning/svm-kernel>`: due archi intrecciati, una forma che nessuna
retta separa e nessuna gaussiana descrive. Addestriamo il flusso a raddrizzare
gli archi con un solo obiettivo, la verosimiglianza, e al modello addestrato
poniamo poi tre domande: la trasformazione si inverte? La densità ha integrale
uno? Il modello distingue le lune dal resto del piano?

```python
import math

import torch
import torch.nn as nn
from sklearn.datasets import make_moons

torch.manual_seed(0)


class Accoppiamento(nn.Module):
    """Una coordinata passa intatta; l'altra viene scalata e traslata in
    funzione della prima.

    La jacobiana e' triangolare per costruzione, quindi il suo determinante e'
    il prodotto degli elementi sulla diagonale: qui una sola scala, che il
    passo restituisce insieme al risultato. La rete che decide scala e
    traslazione NON deve essere invertibile, e infatti non lo e'.
    """

    def __init__(self, scambia, nascosto=64):
        super().__init__()
        self.scambia = scambia
        self.rete = nn.Sequential(nn.Linear(1, nascosto), nn.Tanh(),
                                  nn.Linear(nascosto, nascosto), nn.Tanh(),
                                  nn.Linear(nascosto, 2))

    def _st(self, fissa):
        s, t = self.rete(fissa.unsqueeze(1)).chunk(2, dim=1)
        return torch.tanh(s).squeeze(1), t.squeeze(1)   # tanh: scale sane

    def _ricomponi(self, fissa, mobile):
        return (torch.stack([mobile, fissa], 1) if self.scambia
                else torch.stack([fissa, mobile], 1))

    def avanti(self, x):                      # dati -> latente
        fissa, mobile = (x[:, 1], x[:, 0]) if self.scambia else (x[:, 0], x[:, 1])
        s, t = self._st(fissa)
        return self._ricomponi(fissa, mobile * torch.exp(s) + t), s

    def indietro(self, z):                    # latente -> dati
        fissa, mobile = (z[:, 1], z[:, 0]) if self.scambia else (z[:, 0], z[:, 1])
        s, t = self._st(fissa)
        return self._ricomponi(fissa, (mobile - t) * torch.exp(-s))


class Flusso(nn.Module):
    """Sei accoppiamenti a turni alterni: cosi' ogni coordinata viene
    trasformata e ogni coordinata fa da guida."""

    def __init__(self, n=6):
        super().__init__()
        self.passi = nn.ModuleList(Accoppiamento(i % 2 == 1) for i in range(n))

    def avanti(self, x):
        logdet = torch.zeros(len(x))
        for p in self.passi:
            x, s = p.avanti(x)
            logdet = logdet + s
        return x, logdet

    def indietro(self, z):
        for p in reversed(self.passi):
            z = p.indietro(z)
        return z

    def log_densita(self, x):
        """Il cambio di variabile, scritto: log p(x) = log p(z) + log|det|."""
        z, logdet = self.avanti(x)
        log_gauss = -0.5 * (z ** 2).sum(1) - math.log(2 * math.pi)
        return log_gauss + logdet


X, _ = make_moons(2000, noise=0.06, random_state=0)
X = torch.tensor(X, dtype=torch.float32)
X = (X - X.mean(0)) / X.std(0)

flusso = Flusso()
opt = torch.optim.Adam(flusso.parameters(), lr=3e-3)
for passo in range(1500):
    perdita = -flusso.log_densita(X).mean()          # verosimiglianza, e basta
    opt.zero_grad(); perdita.backward(); opt.step()

# --- Prova 1: e' davvero invertibile? Andata e ritorno, e si controlla.
with torch.no_grad():
    z, _ = flusso.avanti(X)
    errore = (flusso.indietro(z) - X).abs().max().item()
print(f"errore massimo andata e ritorno: {errore:.2e}")

# --- Prova 2: e' davvero una densita'? Si integra su una griglia fitta.
# In due dimensioni la quadratura si puo' ancora fare, e la rifacciamo due
# volte sugli stessi pesi, con il fattore |det| e senza: e' il modo di vedere
# che non e' una rifinitura.
g = torch.linspace(-6, 6, 601)
gx, gy = torch.meshgrid(g, g, indexing="ij")
griglia = torch.stack([gx.reshape(-1), gy.reshape(-1)], 1)
area = (g[1] - g[0]) ** 2
with torch.no_grad():
    z_g, logdet_g = flusso.avanti(griglia)
    log_gauss_g = -0.5 * (z_g ** 2).sum(1) - math.log(2 * math.pi)
print(f"integrale della densita', col fattore:   "
      f"{((log_gauss_g + logdet_g).exp().sum() * area).item():.4f}")
print(f"integrale della densita', senza fattore: "
      f"{log_gauss_g.exp().sum().mul(area).item():.4f}")

# --- Prova 3: la densita' distingue le lune dal resto del piano?
fuori = torch.rand(2000, 2) * 8 - 4
with torch.no_grad():
    print(f"log-densita' media sulle lune:  {flusso.log_densita(X).mean():.2f}")
    print(f"log-densita' media a caso:      {flusso.log_densita(fuori).mean():.2f}")
```

```text
errore massimo andata e ritorno: 1.40e-06
integrale della densita', col fattore:   1.0000
integrale della densita', senza fattore: 0.2394
log-densita' media sulle lune:  -1.31
log-densita' media a caso:      -169.04
```

Le cinque righe stampate rispondono alle tre domande. La prima mostra che la
trasformazione si inverte davvero: un'andata seguita da un ritorno riporta ogni
punto alla posizione di partenza, con un errore di poco più di un milionesimo.
L'errore viene dall'arrotondamento dei numeri a trentadue bit, non da
un'approssimazione del metodo.

La seconda e la terza misura riguardano direttamente la verosimiglianza
esatta, e vanno lette insieme. L'integrale della densità del modello, calcolato
numericamente su una griglia che la copre tutta, vale uno, senza che nessuno
abbia normalizzato la densità a mano. [Vale uno perché il cambio di variabile
lo garantisce]{.pt-matita}, e la terza misura lo conferma togliendo il fattore
e lasciando identici i pesi: senza il fattore l'integrale scende a 0,24, e la
funzione non è più una densità di probabilità.

Il valore 0,24 in sé non ha un significato, perché dipende dal flusso prodotto
da questo addestramento: conta soltanto che sia diverso da uno. Un integrale
pari a uno distingue questa famiglia da quella del {doc}`capitolo sui modelli a
energia </ModelliEnergia/overview>`, dove l'integrale non si può calcolare e
tutto il capitolo ruota attorno al modo di evitarlo.

Le ultime due misure mostrano che il modello ha imparato dove stanno i dati: ai
punti delle lune assegna una log-densità media di circa $-1{,}3$, a punti presi
a caso nel quadrato fra $-4$ e $4$ su ciascun asse, circa $-169$. La
differenza, quasi 168, è espressa in nat, l'unità del logaritmo naturale. Una
differenza di un nat corrisponde a un fattore $e \approx 2{,}7$, e una di 168
nat a un fattore $e^{168}$: tolto il logaritmo, la densità tipica sulle lune
supera quindi di più di settanta ordini di grandezza quella di un punto preso a
caso.

La {numref}`fig-flusso-lune` mostra l'esperimento mentre si svolge: segue gli
stessi punti attraverso i sei accoppiamenti, e rende visibile un fatto che dai
numeri stampati non si vede. A ogni passo si muove una sola delle due
coordinate, mentre l'altra resta dov'è, ed è questo il vincolo che rende
immediato il calcolo del determinante. A metà del percorso la nuvola si allarga
a più del doppio, e poi si richiude sulla gaussiana.

Nella figura la gaussiana d'arrivo è vista dall'alto, disegnata con i punti che
vi finiscono: una macchia tonda attorno all'origine, fitta al centro e sempre
più rada verso i bordi. La forma a campana che ci si aspetterebbe sta nella
dimensione che il disegno non ha, cioè nell'altezza della densità sopra il
piano, che è massima nell'origine, dove i punti si addensano.

```{figure} ../figures/lune-si-raddrizzano.svg
:name: fig-flusso-lune
:alt: Una nuvola di punti dentro un riquadro con un reticolo di riferimento. All'inizio i punti disegnano due archi intrecciati, le due lune, uno in un colore e uno nell'altro. A ogni passo l'intera nuvola si deforma, ma si sposta lungo una sola direzione per volta: prima solo in verticale, poi solo in orizzontale, e così alternando per sei passi. A metà strada la nuvola si allarga fino a occupare quasi tutto il riquadro, poi si richiude. Alla fine gli archi non ci sono più e i punti formano una macchia tonda centrata sull'origine, con i due colori mescolati. Due righe di testo sotto il riquadro dicono, a ogni passo, quale delle due direzioni si sta muovendo e quanto è larga la nuvola nei due sensi.
:width: 95%

Le due lune diventano in sei accoppiamenti una gaussiana, vista dall'alto come
una macchia tonda di punti. A ogni passo si muove una sola coordinata, e la
larghezza di quella ferma non cambia; l'altra intanto si allarga, si stringe, e
alla fine torna a uno su tutti e due gli assi.
```

## Glow, e il prezzo dell'invertibilità

Un passo successivo a RealNVP è **Glow** {cite}`kingma2018glow`, che cambia il
modo in cui le coordinate si rimescolano fra uno strato di accoppiamento e il
successivo. In RealNVP la divisione in due gruppi è fissa (a scacchiera o per
canali), e i gruppi si scambiano i ruoli a turni alterni: è una scelta fatta da
chi progetta il modello, uguale per tutti i dati e non adattata a essi.

Glow inserisce fra uno strato e l'altro una **convoluzione invertibile
$1 \times 1$**, cioè una matrice $\mathbf{W}$ di $c \times c$ pesi applicata ai
$c$ canali di ogni pixel. Questa matrice generalizza lo scambio fisso fra i
gruppi, che è una permutazione, e si apprende insieme al resto del modello.

Gli autori misurano il guadagno confrontando i due modelli interi. Su CIFAR-10,
una raccolta di piccole fotografie a colori, si passa dai $3{,}49$ bit per
dimensione di RealNVP ai $3{,}35$ di Glow. I bit per dimensione sono i bit
che servono in media per scrivere ciascun numero dell'immagine, e un valore più
basso indica un modello migliore. Glow, però, cambia anche la normalizzazione
interna e divide le coordinate soltanto per canali: il miglioramento fra i due
modelli interi non va quindi attribuito alla sola convoluzione, il cui effetto
gli autori misurano a parte, a parità del resto.

La stessa architettura ha generato nel 2018 volti a $256 \times 256$ pixel, con
un modello addestrato su immagini ridotte a 5 bit per canale. Se ci si sposta
lungo una linea retta nel suo spazio latente, un volto si trasforma in un
altro.

Sulle immagini, però, i flussi sono rimasti per anni dietro la diffusione nella
qualità dei campioni, e il vincolo dell'invertibilità spiega questo ritardo
meno di quanto sembri. Una trasformazione invertibile conserva la dimensione:
un flusso che lavora sui pixel di una fotografia a colori di $512 \times 512$
opera su 786.432 numeri, senza poterne scartare nemmeno uno.

Anche la diffusione, d'altra parte, conserva la dimensione, perché il latente
rumoroso ha la stessa forma di quello pulito. La diffusione latente lavora su
16.384 numeri, quarantotto volte meno di quelli dell'immagine (il fattore già
calcolato nella {doc}`sezione su Stable Diffusion
</ModelliDiffusione/stable-diffusion>`). Ci riesce perché davanti al modello
c'è un autoencoder, la rete che comprime l'immagine e poi la ricostruisce. Lo
stesso autoencoder si può mettere davanti a un flusso, e allora la
verosimiglianza vale per il latente e non più per l'immagine, come quando,
nella sezione {doc}`un pixel alla volta <pixel-per-pixel>`, l'autoregressione
passa dai pixel ai token.

[Il vincolo pesa invece sull'espressività di ciascuno strato]{.pt-matita}. Uno
strato di accoppiamento, che deve essere invertibile e
avere un determinante facile da leggere, deforma poco lo spazio, e per
trasformare una gaussiana in una distribuzione di fotografie servono pile di
strati lunghe e costose. Il divario dipendeva quindi dall'architettura più che
dalla famiglia di modelli, come mostrano due lavori del 2025 dello stesso
gruppo di ricerca.

TarFlow {cite}`zhai2025tarflow` sostituisce gli accoppiamenti con strati
autoregressivi composti da blocchi Transformer e lavora direttamente sui pixel.
Su ImageNet a $64 \times 64$ ottiene $2{,}99$ bit per dimensione, meno di tutti
i modelli di diffusione e autoregressivi con cui si confronta. Addestrato con
rumore gaussiano aggiunto ai pixel, e con i campioni ripuliti dal rumore alla
fine, produce immagini che gli autori giudicano di qualità paragonabile a
quella della diffusione.

STARFlow {cite}`gu2025starflow` porta la stessa idea nel latente di un
autoencoder. In tutti e due i modelli, però, la generazione torna sequenziale:
uno strato autoregressivo si valuta in un passaggio ma si inverte una posizione
alla volta. L'esattezza della verosimiglianza ha comunque un costo, che si
manifesta nella profondità della rete o nel tempo di generazione più che nella
dimensione.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un flusso non descrive direttamente i dati: costruisce una macchina che li
  raddrizza, portandoli su una nuvola semplice di cui si sa tutto. Siccome la
  macchina si usa nei due sensi, generare vuol dire estrarre un punto dalla
  nuvola e farlo tornare indietro.
- Una macchina che deforma lo spazio richiede un fattore di correzione: la
  stessa acqua su un tavolo tre volte più lungo sta tre volte più bassa, e un
  flusso, che ragiona nel verso opposto, moltiplica per quel fattore. Senza il
  fattore l'area sotto la curva non vale più uno, e una curva la cui area non
  vale uno non è una probabilità. Il calcolo su una campana resa tre volte più
  larga lo mostra: con il fattore la curva calcolata coincide con quella
  misurata e la sua area vale 1; senza, la curva è tre volte troppo alta e
  l'area vale 3.
- In molte dimensioni il calcolo del fattore richiede già un miliardo di
  operazioni su una figurina. La soluzione è costruire la macchina in modo che
  il fattore si legga direttamente: una parte delle coordinate passa intatta,
  l'altra viene scalata e traslata in base alla prima. La rete che decide come,
  cioè il pezzo che impara, non ha vincoli, perché l'invertibilità dipende dal
  modo in cui i pezzi sono montati e non da quel pezzo.
- Il costo di questa costruzione sta nella profondità. Una macchina che si usa
  nei due sensi non può scartare niente, ma questo, di per sé, non la
  penalizza: anche la diffusione restituisce tanti numeri quanti ne riceve, e a
  tutte e due si può mettere davanti un compressore. Conta invece il fatto che
  ogni passo, per restare invertibile e con il fattore leggibile senza calcoli
  costosi, deforma poco lo spazio, e per passare da una nuvola a una
  fotografia servono pile di passi lunghissime. Sulle fotografie questa
  famiglia è rimasta per anni dietro la diffusione, finché nel 2025 macchine
  con pezzi più potenti, che però generano una posizione alla volta, l'hanno
  quasi raggiunta. Nel frattempo i flussi sono rimasti in uso dove serve il
  numero esatto che restituiscono.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Cambio di variabile: $\log p_X(\mathbf{x}) = \log p_Z(f(\mathbf{x})) +
  \log\lvert\det \mathbf{J}_f(\mathbf{x})\rvert$, con $f$ diffeomorfa che
  porta i dati al latente; nel verso opposto il termine del determinante
  cambia segno. I logaritmi dei determinanti si sommano lungo
  la composizione, ciascuno valutato nel punto in cui il suo passo lavora. Si
  addestra per massima verosimiglianza, cioè minimizzando
  $D_{\mathrm{KL}}(p_{\text{dati}}\,\|\,p_X)$.
- Due vincoli: $f$ conserva la dimensione, e $\det \mathbf{J}$ ha costo
  $\mathcal{O}(D^3)$ in generale.
- Strato di accoppiamento: partizione (non necessariamente a metà)
  $\mathbf{x} = (\mathbf{x}_a, \mathbf{x}_b)$, con
  $\mathbf{z}_a = \mathbf{x}_a$ e $\mathbf{z}_b =
  \mathbf{x}_b \odot \exp(\mathbf{s}(\mathbf{x}_a)) + \mathbf{t}(\mathbf{x}_a)$,
  con $\exp$ elemento per elemento. La forma additiva
  ($\mathbf{s} \equiv \mathbf{0}$) è di NICE {cite}`dinh2015nice` ed è a volume
  costante, $\det \mathbf{J} = 1$; la scala è di RealNVP
  {cite}`dinh2017density`. La jacobiana è triangolare a blocchi con identità in
  alto a sinistra, quindi $\log\lvert\det\rvert = \sum_{i \in b}
  s_i(\mathbf{x}_a)$, perché $\mathbf{s}$ è il *logaritmo* della scala:
  costo lineare. L'inversa è esplicita, e $\mathbf{s}, \mathbf{t}$ possono
  essere reti arbitrarie e non invertibili.
- Glow {cite}`kingma2018glow` sostituisce la permutazione fissa fra i due
  blocchi con una convoluzione $1\times1$ invertibile di peso $\mathbf{W}$
  ($c \times c$): su un tensore $h \times w \times c$ contribuisce $h\,w\,
  \log\lvert\det\mathbf{W}\rvert$ al logaritmo del determinante, e
  $\det\mathbf{W}$ costa $\mathcal{O}(c^3)$ nei soli canali, $\mathcal{O}(c)$
  con la parametrizzazione LU.
- $f$ conserva la dimensione: su $512\times512\times3$ le dimensioni sono
  $786.432$ anche in uscita. Non è questo vincolo a separare i flussi dalla
  diffusione, che conserva anch'essa la dimensione e lavora sulle $16.384$
  dimensioni del latente di Stable Diffusion (il fattore 48) grazie
  all'autoencoder posto davanti; lo stesso si fa con un flusso
  {cite}`gu2025starflow`, e la verosimiglianza vale allora per il latente. Il
  limite strutturale è l'espressività di ciascuno strato invertibile con un
  determinante trattabile, che va compensata impilando molti strati: è la
  ragione per cui la famiglia è rimasta a lungo marginale nella generazione di
  immagini. I flussi autoregressivi a Transformer hanno colmato buona parte del
  divario (TarFlow {cite}`zhai2025tarflow`, 2025: $2{,}99$ bit per dimensione
  su ImageNet $64 \times 64$), a costo di un campionamento sequenziale. La
  famiglia resta in uso nella stima di densità, nell'inferenza variazionale e
  come base teorica dei metodi continui.
```

`````

I vincoli dei flussi sono pesanti, e accettarli ha senso solo se il numero
esatto serve a qualcosa. La sezione {doc}`A che serve saperlo <a-che-serve>`
mostra anche in quali casi la verosimiglianza, usata come misura, non basta.
