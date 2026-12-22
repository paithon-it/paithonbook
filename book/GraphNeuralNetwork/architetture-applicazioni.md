---
titolo_ricerca: "GraphSAGE, GAT e Graph Transformer: oltre la GCN"
descrizione: "GraphSAGE, GAT e Graph Transformer a confronto: come
  generalizzare, pesare i vicini, distinguere i grafi. Con applicazioni, limiti
  e strumenti."
---
# Oltre la GCN: GraphSAGE, GAT e applicazioni

La *Graph Convolutional Network* (GCN) della {doc}`sezione sul message passing
</GraphNeuralNetwork/message-passing>` è un modello semplice. A ogni strato i
messaggi dei vicini si sommano con pesi fissi, determinati dai gradi dei nodi;
la somma si moltiplica poi per i pesi appresi e passa per una non linearità.
Con due soli strati la GCN classifica i nodi di un grafo di citazioni meglio
dei metodi basati sui cammini casuali. Su un grafo reale, però, ha due limiti
che si fanno sentire subito.

Il primo limite riguarda i nodi nuovi. Nella procedura di Kipf e Welling la GCN
si addestra vedendo tutto il grafo in una volta sola, e soltanto quel grafo: è
l'impostazione che la {doc}`sezione «Il mondo come grafo»
</GraphNeuralNetwork/dati-a-grafo>` ha chiamato transduttiva. Un utente che si
iscrive oggi a un social, ad esempio, non c'era quando la rete è stata
addestrata. Il problema non sta nei parametri che la rete ha imparato, che
andrebbero bene anche per lui, perché sono gli stessi per tutti i nodi. Sta
invece nella procedura di addestramento, che richiede di avere davanti l'intero
grafo fin dall'inizio.

Il secondo limite riguarda la scala, e lo si vede seguendo a ritroso le
dipendenze del calcolo. Per calcolare lo stato di un nodo servono gli stati di
tutti i suoi vicini, per calcolare questi servono quelli dei vicini dei vicini,
e così via: a ogni strato l'insieme dei nodi coinvolti si allarga di un anello.
Su un grafo con miliardi di archi, dove alcuni nodi molto popolari hanno milioni
di connessioni, bastano due o tre anelli perché quell'insieme arrivi a coprire
mezza rete.

A tutti e due i limiti risponde *GraphSAGE*, che si addestra su vicinati
campionati ed è alla base di PinSage, il sistema di raccomandazione che
Pinterest ha messo in produzione. La *Graph Attention Network* (GAT) aggiunge
un'idea diversa: pesare i vicini con l'attenzione, invece che con i soli gradi.
Vengono poi le applicazioni: ciò che oggi si riesce a fare con questi
modelli.

## GraphSAGE: imparare a generalizzare

La svolta arriva nel 2017 da Will Hamilton, Rex Ying e Jure Leskovec, a
Stanford, con un modello che porta nel nome le sue due idee: **GraphSAGE**,
dove SAGE sta per *SAmple and aggreGatE*, cioè «campiona e aggrega»
{cite}`hamilton2017inductive`. La prima idea è estrarre a caso un campione di
vicini invece di considerarli tutti; la seconda è combinare in un solo vettore
le informazioni dei vicini estratti.

`````{tab} Elementare

GraphSAGE cambia il modo di addestrare la rete partendo da una domanda
semplice. Che cosa succederebbe se l'addestramento, invece di guardare l'intero
grafo una volta per tutte, guardasse ogni volta un solo nodo con i suoi
dintorni? La rete imparerebbe fin dall'inizio a lavorare su pezzi di grafo
sempre diversi, e ne ricaverebbe una ricetta del tipo «prendi la
persona, guarda i suoi amici, combina le loro informazioni nel modo giusto».
[Puoi applicare una ricetta così anche a una persona che non hai mai visto,
purché tu sappia chi sono i suoi amici]{.pt-matita}. Questo modo di lavorare si
chiama **induttivo**: la rete non impara *i risultati*, impara *come si
calcolano*, e quel «come» funziona anche per i nuovi arrivati e per reti
diverse da quella usata nell'addestramento (un utente iscritto stamattina, la
molecola di un antibiotico nuovo).

La seconda idea serve a contenere il lavoro. Se una persona ha diecimila
contatti, ascoltarli tutti a ogni giro è impraticabile, e viene da chiedersi se
non basti un campione. GraphSAGE, a ogni strato, non prende tutti i vicini: ne
estrae a caso un numero fisso (diciamo venticinque) e combina soltanto quelli.
È come farsi un'idea di un quartiere intervistando alcuni abitanti scelti a
caso invece di intervistarli tutti, con molta meno fatica. Nel pannello di
sinistra della {numref}`fig-gnn-graphsage-gat` i tre vicini pieni sono quelli
estratti; gli altri, a questo giro, restano fuori.

Un sondaggio a campione, però, non dà mai due volte lo stesso risultato: se lo
rifai domani bussando ad altre venticinque porte, il numero cambia. Quando si
cerca una media questo è un problema minore, perché gli scarti in più e in meno
tendono a compensarsi. Quando si cerca il valore più alto, invece, lo scarto va
sempre dalla stessa parte: il reddito più alto del quartiere, chiesto a
venticinque porte su diecimila, è quasi sempre più basso di quello vero. Per
questo, quando c'è il tempo di bussare a tutte le porte, si bussa a tutte.

`````

`````{tab} Superiore

GraphSAGE riformula lo schema $\mathrm{AGGREGATE}$–$\mathrm{UPDATE}$ del message
passing in forma esplicitamente induttiva. Al passo $k$, per ogni nodo $v$, si
calcola:

$$
\mathbf{h}_{\mathcal{N}(v)}^{(k)} = \mathrm{AGGREGATE}_k\big(\{\, \mathbf{h}_u^{(k-1)} : u \in \mathcal{S}(v) \,\}\big),
\qquad
\mathbf{h}_v^{(k)} = \sigma\!\Big(\mathbf{W}^{(k)} \big[\, \mathbf{h}_v^{(k-1)} \;\|\; \mathbf{h}_{\mathcal{N}(v)}^{(k)} \,\big]\Big),
$$

dove $\|$ indica la concatenazione, $\sigma$ una non linearità e
$\mathbf{W}^{(k)}$ i pesi condivisi dello strato $k$. L'elemento decisivo è
$\mathcal{S}(v) \subseteq \mathcal{N}(v)$, un sottoinsieme dei vicini di
dimensione fissa, campionato uniformemente. È il campionamento a rendere il
costo per nodo indipendente dal grado: con $S$ vicini campionati per strato e
$K$ strati, il sottografo che alimenta un nodo ha al più $S^K$ foglie, per
quanto grande sia il grafo. Poiché $\mathbf{W}^{(k)}$ e le funzioni di
aggregazione sono gli stessi per tutti i nodi, e di ciascuno usano soltanto le
feature, [il modello si applica senza modifiche a nodi e grafi mai
visti]{.pt-matita}: l'inferenza su un nodo nuovo richiede soltanto di
conoscerne il vicinato, non di riaddestrare la rete.

La stessa condivisione dei pesi è presente anche nella GCN, che infatti si può
applicare a nodi nuovi, a patto di ricalcolare $\hat{\mathbf{A}}$ sul grafo
allargato, perché il nuovo arrivato cambia i gradi dei suoi vicini. La
differenza sta nell'addestramento: GraphSAGE lo esegue su vicinati campionati
invece che sul grafo intero, e in questo modo abitua i pesi a pezzi di grafo
sempre diversi.

Due dettagli dell'algoritmo completano il quadro. Il primo è che dopo ogni
strato lo stato si normalizza, $\mathbf{h}_v^{(k)} \leftarrow
\mathbf{h}_v^{(k)} / \lVert \mathbf{h}_v^{(k)} \rVert_2$. Il secondo riguarda
il caso in cui mancano le etichette: allora la rete si addestra con
la loss di skip-gram sui cammini casuali, $\mathcal{L} = -\log
\sigma(\mathbf{z}_u^\top \mathbf{z}_v) - Q\, \mathbb{E}_{v_n \sim P_n}\log
\sigma(-\mathbf{z}_u^\top \mathbf{z}_{v_n})$, dove $\sigma$ qui è la sigmoide,
$v$ è un nodo che compare vicino a $u$ in un cammino breve, $P_n$ è la
distribuzione da cui si estraggono i negativi e $Q$ il loro numero. È lo stesso
obiettivo di skip-gram con *negative sampling* che node2vec usa sui cammini
(DeepWalk usava invece la softmax gerarchica), con una differenza: qui
$\mathbf{z}_u = \mathbf{h}_u^{(K)}$ è l'uscita di una funzione delle feature,
mentre in node2vec è una riga di una tabella.

La funzione $\mathrm{AGGREGATE}$ dovrebbe restare invariante rispetto
all'ordine dei vicini, e Hamilton e colleghi ne propongono tre varianti:

- **mean**: la media, eventualmente pesata, dei vettori dei vicini. Con una
  piccola modifica (si somma $v$ ai suoi vicini prima della media, invece di
  concatenarlo) si ottiene la variante convoluzionale, che gli autori stessi
  descrivono come «un'approssimazione lineare grossolana» di una convoluzione
  spettrale localizzata. Questa variante non è però un caso particolare della
  GCN. La sua media corrisponde all'operatore
  $\tilde{\mathbf{D}}^{-1}\tilde{\mathbf{A}}$, cioè alla normalizzazione per
  righe che la sezione sul message passing aveva scartato in favore di quella
  simmetrica, $\hat{\mathbf{A}}$. Sulla catena di quattro nodi di quella
  sezione, con $\mathbf{X} = (1,2,3,4)^\top$, un passo dei due operatori dà
  rispettivamente $(1{,}500,\, 2{,}000,\, 3{,}000,\, 3{,}500)$ e
  $(1{,}316,\, 2{,}075,\, 3{,}300,\, 3{,}225)$. Sul primo nodo la media per
  righe è più alta del $14\%$ ($1{,}500 / 1{,}316$), e il risultato si
  controlla a mente, perché la prima riga è semplicemente $(1+2)/2$.
- **pool**: ogni vicino passa per uno stesso piccolo strato denso, e dei
  risultati si prende il massimo elemento per elemento (*max-pooling*),
  $\max\{\sigma(\mathbf{W}_{\text{pool}}\,\mathbf{h}_u + \mathbf{b}) :
  u \in \mathcal{S}(v)\}$. L'aggregatore è simmetrico, perché il massimo non
  dipende dall'ordine.
- **LSTM**: più espressiva, ma per sua natura sensibile all'ordine; la si rende
  utilizzabile applicandola a permutazioni casuali dei vicini.

Il risparmio di calcolo ha una conseguenza meno evidente: il campionamento rende
aleatorio il passaggio in avanti, e non allo stesso modo per i tre aggregatori.
La media su un campione è uno stimatore non distorto della media completa. Il
massimo su un campione è invece sistematicamente più basso del massimo vero, e
la distorsione cresce con il grado. Una somma su un campione sarebbe distorta di
un fattore $S/\deg(v)$. Anche lo stimatore non distorto smette di esserlo non
appena attraversa la non linearità (disuguaglianza di Jensen), con una
distorsione che al secondo ordine cresce con la varianza della stima: per
questo esiste un'intera letteratura sulla riduzione della varianza nel
campionamento su grafo. In pratica, all'inferenza si preferisce il vicinato
completo quando il grado lo consente. Infine, $\mathcal{S}(v)$ non è
propriamente un sottoinsieme, perché quando la dimensione del campione supera
il grado si campiona con reinserimento.

`````

In PyTorch, con la libreria PyTorch Geometric, uno strato GraphSAGE si scrive
in una riga: è la `SAGEConv`, che nel modello compare due volte. Il
campionamento dei vicini nel codice non si vede, perché non è compito dello
strato: se ne occupa un componente a parte, il `NeighborLoader`, che fornisce
alla rete un pezzo di grafo alla volta invece del grafo intero. In questo modo
si può addestrare la rete anche quando il grafo intero non entrerebbe nella
memoria della GPU.

```python
import torch
from torch import nn
from torch_geometric.nn import SAGEConv

class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        # aggr="mean" è il default; il pool del paper è aggr="max" con
        # project=True, e la norma L2 dopo ogni strato è normalize=True
        self.conv1 = SAGEConv(in_dim, hid_dim, aggr="mean")
        self.conv2 = SAGEConv(hid_dim, out_dim, aggr="mean")

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))  # 1ª iterazione di vicinato
        return self.conv2(x, edge_index)           # 2ª iterazione
```

La {numref}`fig-gnn-graphsage-gat` confronta il vicinato di GraphSAGE con
quello della GAT, il modello successivo: nel pannello di sinistra si tengono
soltanto alcuni vicini, estratti a caso, mentre in quello di destra si tengono
tutti, ciascuno con il proprio peso.

```{figure} ../figures/gnn-graphsage-gat.svg
:name: fig-gnn-graphsage-gat
:alt: "A sinistra GraphSAGE: un nodo centrale con sei vicini, di cui solo tre campionati (pieni, archi solidi) e tre sbiaditi (archi tratteggiati); si aggrega solo il sottoinsieme campionato. A destra GAT: lo stesso nodo con gli stessi sei vicini tutti presenti, ma gli archi hanno spessore diverso, proporzionale al peso di attenzione, dal più grosso in alto a sinistra al più sottile in basso a sinistra."
:width: 100%

Due modi di considerare lo stesso vicinato. GraphSAGE (a sinistra) ne
*campiona* un sottoinsieme e ne aggrega gli elementi alla pari, per poter
lavorare su grafi enormi. La GAT (a destra) tiene tutti i vicini ma li pesa con
l'attenzione: più grosso è il tratto dell'arco, più quel vicino conta.
```

## GAT: non tutti i vicini contano uguale

GraphSAGE tratta alla pari i vicini campionati: nella media ciascuno pesa
quanto gli altri. Non sempre è una scelta ragionevole. In una molecola non
tutti i legami di un atomo sono ugualmente informativi, e in un social l'amico
stretto conta più del contatto occasionale. Un meccanismo che assegna pesi
diversi agli elementi esiste già, ed è stato usato su larga scala: è
l’attenzione del {doc}`capitolo sui Transformer </Transformers/overview>`. La
*Graph Attention Network* (GAT), proposta nel 2018 da Petar Veličković e
colleghi, la porta sui grafi con un modo suo di calcolare i pesi
{cite}`velickovic2018graph`.

`````{tab} Elementare

Ricordi l'evidenziatore della {doc}`sezione sull'attenzione
</Transformers/attenzione>`? Davanti a una parola, il modello ripassava tutte
le altre e le colorava con intensità diverse, a seconda di quanto contavano. La
GAT fa la stessa cosa sui vicini di un nodo del grafo. Quando aggiorna un nodo
non calcola più una media in cui tutti valgono uguale. Prima decide, vicino per
vicino, *quanto* pesarlo, e assegna a ciascuno un voto fra 0 e 1, con i voti
che sommano a 1. Poi calcola la media *pesata* con quei voti, cioè moltiplica
ogni bigliettino per il voto del suo mittente e poi li somma.

Un nodo con tre vicini distribuisce quattro voti, uno per ciascun vicino e
uno per sé stesso: $0{,}53$ al primo vicino, $0{,}20$ al secondo, $0{,}07$ al
terzo, e $0{,}20$ a sé stesso. Se sommi i quattro voti ottieni $1$. Il voto a sé
stesso viene dalla regola dei cappi, che vale anche qui: un nodo è vicino di sé
stesso, altrimenti dimenticherebbe la propria scheda. Il primo vicino determina
poco più della metà del nuovo stato, il terzo è quasi ignorato, e il nodo
stesso ne conserva un quinto. Nessuno scrive a mano questi voti, e la rete
non li memorizza una volta per tutte: li calcola ogni volta guardando il nodo e
il vicino, e con l'addestramento impara il modo di calcolarli. Nel pannello
di destra della {numref}`fig-gnn-graphsage-gat` lo spessore di ogni arco
rappresenta il peso di attenzione: il vicino con l'arco più grosso riceve la
quota maggiore, gli altri contano meno.

Nell'attenzione dei Transformer ogni parola guarda tutte le altre parole della
frase: è, in fondo, un'attenzione su un grafo *completo*, in cui ogni parola è
collegata a ogni altra. La GAT esegue la stessa operazione su un grafo
*qualunque*, in cui ogni nodo guarda soltanto i vicini a cui è collegato. [Il
modo di assegnare i voti cambia nei due casi, mentre la struttura resta la
stessa]{.pt-matita}: un voto per ciascuno, e poi la media pesata.

`````

`````{tab} Superiore

In uno strato GAT ogni nodo calcola un punteggio di attenzione verso ciascun
vicino, e poi normalizza i punteggi con una softmax sul vicinato. Indicando con
$\mathbf{h}_i$ le feature del nodo $i$ e con $\mathbf{W}$ una trasformazione
lineare condivisa, si ha

$$
\alpha_{ij} = \frac{\exp\!\Big(\mathrm{LeakyReLU}\big(\mathbf{a}^{\top}[\,\mathbf{W} \mathbf{h}_i \,\|\, \mathbf{W} \mathbf{h}_j\,]\big)\Big)}
{\sum_{k \in \mathcal{N}(i) \cup \{i\}} \exp\!\Big(\mathrm{LeakyReLU}\big(\mathbf{a}^{\top}[\,\mathbf{W} \mathbf{h}_i \,\|\, \mathbf{W} \mathbf{h}_k\,]\big)\Big)},
\qquad
\mathbf{h}_i' = \sigma\!\Big(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij}\, \mathbf{W} \mathbf{h}_j\Big),
$$

dove il vicinato, come nell'articolo originale, comprende il nodo stesso ($j$
varia in $\mathcal{N}(i) \cup \{i\}$): senza questo cappio il nodo
dimenticherebbe la propria feature, ed è il difetto che i cappi della GCN
erano nati per evitare. Nella formula $\|$ indica la concatenazione e
$\mathbf{W} \in \mathbb{R}^{F' \times F}$ la trasformazione lineare condivisa.
Poiché moltiplica a sinistra, questa matrice ha le dimensioni scambiate
rispetto alla $\mathbf{W}^{(l)}$ della GCN, che moltiplicava a destra. Il
vettore di parametri appreso $\mathbf{a} \in \mathbb{R}^{2F'}$ ha lunghezza
$2F'$ perché deve moltiplicare due vettori concatenati, e il punteggio che ne
risulta è uno scalare. Infine $\mathrm{LeakyReLU}$ è la non linearità applicata
al punteggio (con pendenza $0{,}2$ per gli ingressi negativi) e $\sigma$ è
quella finale. Il coefficiente $\alpha_{ij}$ dice quanto il nodo $i$ pesa il
vicino $j$, e la softmax garantisce che
$\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij} = 1$.

Rispetto alla *scaled dot-product attention* dei Transformer [la struttura,
fatta di pesi calcolati con una softmax e di una media pesata, è la
stessa]{.pt-matita}, ma cambiano due cose. La prima è il modo di calcolare il
punteggio: nella GAT una piccola rete con $\mathbf{a}$ e la
$\mathrm{LeakyReLU}$, nel Transformer il prodotto scalare fra query e chiavi
diviso per la radice della dimensione delle chiavi, da cui il nome *scaled*.
La seconda è che nella GAT non esiste una proiezione separata per i *value*:
la stessa $\mathbf{W}$ svolge due funzioni, cioè serve a costruire il
punteggio e produce il vettore che poi viene mediato, mentre il Transformer
tiene distinte $\mathbf{W}_Q$, $\mathbf{W}_K$ e $\mathbf{W}_V$.

Il punteggio della GAT ha però un limite che la formula non mostra. Scrivendo
$\mathbf{a} = [\mathbf{a}_1 \,\|\, \mathbf{a}_2]$ si ha
$\mathbf{a}^\top[\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_j] =
\mathbf{a}_1^\top\mathbf{W}\mathbf{h}_i +
\mathbf{a}_2^\top\mathbf{W}\mathbf{h}_j$, e la LeakyReLU è monotona crescente.
Ne segue che l'ordine dei vicini secondo $\alpha_{ij}$ dipende soltanto dal
termine in $j$, ed è lo stesso per ogni nodo $i$ che li considera: su un
vicinato comune, il vicino preferito da un nodo è il preferito da tutti. Brody,
Alon e Yahav chiamano questa attenzione *statica*, e la correggono spostando la
non linearità prima del prodotto con $\mathbf{a}$, $e_{ij} = \mathbf{a}^\top
\mathrm{LeakyReLU}\big(\mathbf{W}[\mathbf{h}_i \,\|\, \mathbf{h}_j]\big)$, dove
$\mathbf{W}$ ha ora $2F$ colonne e $\mathbf{a}$ ha $F'$ componenti. Il modello
che ne risulta, GATv2, ha un'attenzione dinamica allo stesso costo
{cite}`brody2022attentive`. Per uno strato e una testa il costo è
$O(|V|FF' + |E|F')$, lineare nel numero di archi.

Svolgiamo un esempio a mano. Un nodo $i$ ha tre vicini, i cui punteggi,
calcolati dopo la $\mathrm{LeakyReLU}$, valgono $e_{i1}=2$, $e_{i2}=1$ ed
$e_{i3}=0$; il punteggio del cappio, cioè quello che il nodo assegna a sé
stesso, vale $e_{ii}=1$. La softmax si calcola su tutti e quattro i termini, e
il denominatore è $e^{2}+e^{1}+e^{0}+e^{1} \approx 13{,}83$:

$$
\alpha_{i1} = \frac{7{,}39}{13{,}83} \approx 0{,}53,
\quad
\alpha_{i2} = \frac{2{,}72}{13{,}83} \approx 0{,}20,
\quad
\alpha_{i3} = \frac{1}{13{,}83} \approx 0{,}07,
\quad
\alpha_{ii} = \frac{2{,}72}{13{,}83} \approx 0{,}20 .
$$

I quattro pesi sommano a $1$, come devono. Il primo vicino domina
l'aggregazione con poco più della metà del peso, il terzo è quasi ignorato, e
il nodo stesso contribuisce per un quinto al nuovo stato.

Come nei Transformer, si usano più teste in parallelo (*multi-head*): $H$
meccanismi di attenzione indipendenti, ciascuno con i suoi coefficienti
$\alpha_{ij}^{m}$ e la sua $\mathbf{W}^{m}$, che permettono al modello di
pesare i vicini secondo criteri diversi contemporaneamente. Negli strati
intermedi i risultati delle teste si concatenano,

$$
\mathbf{h}_i' = \Big\Vert_{m=1}^{H} \,\sigma\Big(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij}^{m}\, \mathbf{W}^{m} \mathbf{h}_j\Big) \in \mathbb{R}^{HF'},
$$

mentre nello strato finale si mediano, e la non linearità si applica dopo la
media,

$$
\mathbf{h}_i' = \sigma\Big(\frac{1}{H} \sum_{m=1}^{H} \sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij}^{m}\, \mathbf{W}^{m} \mathbf{h}_j\Big).
$$

`````

Anche la GAT, in PyTorch Geometric, è uno strato pronto all'uso. L'argomento
`heads` fissa il numero di teste di attenzione, le stesse del capitolo sui
Transformer: meccanismi che lavorano in parallelo sugli stessi vicini, ciascuno
libero di pesarli secondo un criterio suo. Negli strati intermedi i risultati
delle teste si concatenano (`concat=True`), e per questo la dimensione
dell'uscita cresce in proporzione al numero di teste; nell'ultimo strato si
calcola invece la media, perché lì serve una risposta sola (nell'esempio la
testa finale è una, e la media non cambia niente). L'esempio usa un anello di
sei nodi con quattro feature ciascuno, sedici canali per testa e tre classi in
uscita:

```python
import torch
from torch_geometric.nn import GATConv

torch.manual_seed(0)
# un anello di sei nodi, ogni arco scritto nei due versi; quattro feature
sorgenti = torch.arange(6)
destinazioni = (sorgenti + 1) % 6
edge_index = torch.cat([torch.stack([sorgenti, destinazioni]),
                        torch.stack([destinazioni, sorgenti])], dim=1)
x = torch.randn(6, 4)

# 8 teste concatenate: l'uscita ha dimensione 16 * 8 = 128
conv1 = GATConv(4, 16, heads=8, concat=True)
# strato finale: le teste si mediano invece di concatenarsi
conv2 = GATConv(16 * 8, 3, heads=1, concat=False)

h = torch.relu(conv1(x, edge_index))
print(tuple(h.shape), tuple(conv2(h, edge_index).shape))
```

```text
(6, 128) (6, 3)
```

## Dal nodo al grafo intero, e fin dove si riesce a distinguere

Finora i modelli hanno prodotto un vettore *per ogni nodo*. I compiti a livello
di grafo, come «questa molecola è tossica?» o «questo composto uccide i
batteri?», richiedono invece una sola risposta per l'intero grafo. Serve un
passo in più, che riassuma i vettori di tutti i nodi in un solo vettore,
quello del grafo. Questo passo si chiama **readout**, letteralmente «lettura
finale», e il modo in cui lo si esegue decide quali grafi diversi la rete
riuscirà a distinguere fra loro.

`````{tab} Elementare

Dopo una partita ci sono undici voti, uno per giocatore, e ne serve uno solo per
la squadra intera. Le strade più ovvie sono tre: sommare tutti i voti, farne la
media, oppure prendere il massimo, che è il voto del migliore in campo. Sono i
tre modi di fare il readout, e tutti e tre hanno la proprietà che su un grafo
serve: il risultato non cambia se elenchi i giocatori in un altro ordine.

I tre modi sembrano equivalenti, ma non lo sono, perché media e massimo
dimenticano quanti sono i nodi, mentre la somma lo ricorda.

L'esempio più semplice è quello di due molecole i cui atomi, per la rete,
portano tutti lo stesso valore, diciamo $7$; la differenza è che una molecola
ha tre atomi e l'altra sei. Sono molecole diverse, e possono comportarsi in
modo diverso. La somma dà $21$ per la prima e $42$ per la seconda, e le
distingue. La media dà $7$ per tutte e due, e così il massimo: entrambi le
confondono.

Nemmeno la somma, però, distingue tutto, e il suo limite si incontra presto.
Prendi un anello di sei atomi e, accanto, due triangoli da tre atomi ciascuno.
Sia nell'anello sia nei triangoli ogni atomo ha due vicini, ciascuno di quei
vicini ne ha a sua volta due, e così via: il passaparola racconta a ogni atomo
esattamente la stessa storia. Alla fine tutti gli atomi hanno lo stesso valore,
e la somma di sei numeri uguali dà lo stesso totale nei due casi. [Nessuna rete
che funzioni a passaparola, per quanti giri faccia, riesce a distinguere quei
due grafi]{.pt-matita}.

`````

`````{tab} Superiore

Il readout aggrega il multinsieme $\{\!\{\mathbf{h}_v^{(K)} : v \in V\}\!\}$
dei vettori dei nodi in un unico vettore $\mathbf{h}_G \in \mathbb{R}^{F_K}$.
Si parla di multinsieme, e non di insieme, perché due nodi con lo stesso
vettore contano due volte. L'operazione è invariante a permutazione, accetta un
numero variabile di vettori e ne restituisce sempre uno solo, della stessa
lunghezza; tipicamente $\mathbf{h}_G = \sum_v \mathbf{h}_v^{(K)}$,
oppure la media o il massimo. Esistono anche schemi di **pooling gerarchico**
(ad esempio *DiffPool*), che alternano il message passing alla fusione di
gruppi di nodi in super-nodi e costruiscono così il vettore del grafo per
livelli, come il pooling delle CNN accorpa regioni dell'immagine.

La scelta dell'aggregatore determina il **potere espressivo** (*expressive
power*) della rete, cioè l'insieme dei grafi diversi che essa riesce a
distinguere. Il risultato di riferimento è di Xu, Hu, Leskovec e Jegelka, del
2019 {cite}`xu2019powerful`, e lega le GNN a un classico test di isomorfismo,
l’**1-WL** di Weisfeiler–Lehman, noto anche come *color refinement*. Il test
1-WL colora iterativamente i nodi combinando l'etichetta di ciascuno con il
*multinsieme* delle etichette dei vicini, che è la struttura del message
passing. Le versioni di ordine superiore, i test $k$-WL, che l'articolo non
usa, distinguono grafi che 1-WL confonde (nella formulazione più comune da $k =
3$ in poi, perché 2-WL equivale a 1-WL).

Morris e colleghi hanno dimostrato in modo indipendente lo stesso legame fra
GNN e 1-WL, e sono passati anche agli ordini superiori: le loro $k$-GNN
scambiano messaggi fra sottoinsiemi di $k$ nodi invece che fra nodi singoli, da
$k = 3$ in poi sono strettamente più espressive, ma richiedono un numero di
oggetti che cresce come $N^k$ {cite}`morris2019weisfeiler`.

Il nome «test di isomorfismo» promette più di quanto il test mantenga: 1-WL è
un’euristica incompleta, come dichiara lo stesso articolo. Se due grafi
ricevono colorazioni diverse, allora non sono isomorfi; se ricevono colorazioni
uguali, non si può concludere niente. Il controesempio è elementare: un ciclo
di sei nodi e due triangoli separati sono entrambi $2$-regolari, quindi, con
feature iniziali costanti, in tutti e due i grafi ogni nodo ha lo stesso stato
a ogni iterazione, e 1-WL li dichiara indistinguibili. [Di conseguenza lo sono
anche per qualunque GNN a message passing, con qualunque MLP]{.pt-matita}: non
si tratta del limite di un'architettura particolare, ma del tetto dell'intera
famiglia.

Xu e colleghi dimostrano che nessuna GNN a message passing può distinguere due
grafi che 1-WL dichiara indistinguibili (Lemma 2, il tetto teorico), e che una
GNN raggiunge quel tetto (Teorema 3) se ha abbastanza strati e se sono
iniettive tutte e tre le funzioni in gioco: l'aggregazione sul multinsieme dei
vicini, la combinazione con lo stato del nodo stesso e il readout finale. Tutto
il risultato poggia su un'ipotesi che è facile perdere di vista: le feature
d'ingresso provengono da un insieme numerabile. Da qui la gerarchia:

$$
\text{somma} \;\succ\; \text{media} \;\succ\; \text{massimo},
$$

dove $\succ$ va letto nel quadro di Xu e colleghi, cioè come una gerarchia fra
le *informazioni* che i tre aggregatori conservano dopo una mappa appresa. La
somma conserva l'intero multinsieme, con le feature e la loro molteplicità
(quanti vicini ci sono di ciascun tipo); la media lo riduce alla distribuzione,
e perde il conteggio; il massimo lo riduce all'insieme dei tipi presenti, e
perde anche le proporzioni. Sui numeri reali presi da soli, invece, la
gerarchia non è un ordine totale, come mostra un esempio: i multinsiemi
$\{0, 2\}$ e $\{1, 1\}$ hanno la stessa somma e la stessa media, ma massimi
diversi. Nel
quadro dell'articolo la catena vale grazie all'ipotesi di numerabilità.

Su queste basi gli autori costruiscono la **Graph Isomorphism Network** (GIN),
la cui regola di aggiornamento è deliberatamente semplice e iniettiva:

$$
\mathbf{h}_v^{(k)} = \mathrm{MLP}^{(k)}\!\Big( \big(1 + \epsilon^{(k)}\big)\, \mathbf{h}_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} \mathbf{h}_u^{(k-1)} \Big),
$$

dove $\mathrm{MLP}^{(k)} \colon \mathbb{R}^{F_{k-1}} \to \mathbb{R}^{F_k}$ è un
piccolo percettrone multistrato ed $\epsilon^{(k)}$ è uno scalare appreso che
regola il peso del nodo rispetto ai vicini. La variante GIN-0 lo fissa a zero,
e in quel caso la garanzia viene meno: il Corollario 6 la dà per infinite
scelte di $\epsilon$, fra cui tutti gli irrazionali, e lo zero non è fra
queste. Il termine $(1+\epsilon^{(k)})\mathbf{h}_v^{(k-1)}$ è il modo in cui
GIN ottiene la seconda delle tre iniettività, quella della combinazione con lo
stato del nodo. Con abbastanza strati e un readout iniettivo, la somma sui
vicini seguita da un MLP basta perché GIN eguagli il potere di 1-WL, che è il
massimo ottenibile da una GNN a message passing. Resta valida l'avvertenza sul
ciclo e sui due triangoli: quel massimo lascia fuori casi elementari come
questo.

`````

## A cosa servono: la GNN al lavoro

Le GNN si usano oggi con successo in campi molto diversi fra loro, dalla
chimica dei farmaci alle mappe stradali e alla previsione del tempo.

**Chimica e farmaci.** È il terreno naturale delle GNN, perché una molecola
*è* un grafo, con gli atomi nei nodi e i legami negli archi, e prevederne una
proprietà è un compito a livello di grafo. Le reti su grafo sono state provate
sulle molecole fin dall'inizio. Già nel 2000, ad esempio, le reti ricorsive
presentate nell'introduzione al capitolo prevedevano proprietà di molecole
semplici, come la temperatura di ebollizione degli alcani (gli idrocarburi più
elementari), trattando ogni molecola come un albero
{cite}`bianucci2000application`. I modelli di Scarselli e di Micheli, che
lavorano su grafi qualunque, erano valutati su mutagenicità, tossicità e
proprietà degli alcani {cite}`scarselli2009graph,micheli2009neural`.

Nella chimica computazionale l'idea si è diffusa con i *fingerprint molecolari
neurali* di Duvenaud e colleghi, del 2015 {cite}`duvenaud2015convolutional`. Un
*fingerprint*, cioè un'impronta, è il vettore con cui si descrive una molecola
a un modello: quanti anelli contiene, quali gruppi chimici, quali altri
frammenti della sua struttura. Fino ad allora lo si calcolava con una procedura
fissa, scritta da un chimico; nel modello di Duvenaud è la rete a ricavarlo
dalla struttura della molecola, imparando quali parti contano per la proprietà
da prevedere.

Il caso più noto è halicin, un nuovo antibiotico. La rete che lo ha
individuato è una rete a message passing, e la molecola è attiva su batteri
molto diversi fra loro, fra cui il bacillo della tubercolosi e gli
enterobatteri resistenti ai carbapenemi, una delle classi di antibiotici tenute
di riserva per i casi più difficili {cite}`stokes2020deep`.

**Raccomandazione su grafo.** Il caso industriale più celebre è **PinSage**, il
sistema che Pinterest mette in produzione nel 2018 per suggerire contenuti
{cite}`ying2018graph`. Il suo grafo ha da una parte le immagini salvate dagli
utenti e dall'altra le bacheche in cui sono raccolte, con un arco ogni volta che
un'immagine compare in una bacheca. È il grafo bipartito presentato
nell'introduzione, con i nodi divisi in due gruppi e archi soltanto fra un
gruppo e l'altro. PinSage è, nella sostanza, un GraphSAGE portato alla scala
del web: campiona i vicini con brevi cammini casuali e li aggrega, e lavora su
un grafo di tre miliardi di nodi.

**Rilevamento frodi.** Le transazioni finanziarie formano un grafo, con i conti
nei nodi e i pagamenti negli archi, e le frodi si manifestano nelle
*relazioni*: anelli di conti che si rimpallano il denaro, oppure decine di
conti che versano tutti sullo stesso conto, prestato da qualcuno perché il
denaro vi transiti (in gergo, un «mulo»). Un classificatore che esamina i conti
uno per uno non se ne accorge, mentre una GNN, che propaga il segnale lungo gli
archi, può farlo. Per questo l'antiriciclaggio è diventato un banco di prova
per le reti su grafo, e si è rivelato severo: sul grafo di oltre duecentomila
transazioni Bitcoin pubblicato nel 2019, in cui i nodi sono le transazioni, con
le etichette lecita e illecita, una GCN non batteva ancora una foresta casuale
che vedeva, di ogni transazione, le caratteristiche proprie e quelle aggregate
dei vicini diretti {cite}`weber2019anti`.

**Mappe e traffico.** Dal 2020 Google Maps calcola i tempi di percorrenza con
una GNN sviluppata insieme a DeepMind. Il grafo è la rete stradale: i nodi sono
i segmenti di strada, e un arco collega due segmenti che si susseguono sulla
stessa strada o che si incontrano a un incrocio. Il modello prevede i tempi
propagando l'informazione lungo il percorso, e in molte città ha reso più
accurati gli orari di arrivo stimati {cite}`derrowpinion2021eta`.

**Scienza e fisica.** Le GNN sono diventate anche *simulatori*. Reti come
quelle di Sanchez-Gonzalez e colleghi rappresentano un fluido o un materiale
come un grafo di particelle che interagiscono, e imparano a prevederne
l'evoluzione nel tempo {cite}`sanchezgonzalez2020learning`. Lo stesso schema è
alla base di GraphCast {cite}`lam2023graphcast`, che per la previsione
meteorologica rappresenta il pianeta come un grafo di punti sulla superficie
terrestre. Lo si ritrova anche in diverse applicazioni alla fisica delle
particelle, dove i segnali lasciati nei rivelatori diventano i nodi di un
grafo; ne fa il punto una rassegna del 2021 {cite}`shlomi2021graph`.

## I limiti, senza nasconderli

Le GNN hanno limiti noti, e quattro di essi sono oggetto di una letteratura
propria: la profondità, la distanza, la scala e i grafi in cui i nodi collegati
non si somigliano. Una rassegna d'insieme è quella di Wu e colleghi
{cite}`wu2021comprehensive`.

`````{tab} Elementare

Il difetto più curioso è che impilare troppi strati peggiora i risultati. Con
uno strato ogni nodo ascolta i vicini, con due anche i vicini dei vicini; ma
continuando così, dopo un po’ *tutti* finiscono per ascoltare *tutti*, e i nodi
si somigliano sempre di più, come una voce che, passando di bocca in bocca per
tutto il paese, si confonde in un unico mormorio. Il fenomeno si chiama
**oversmoothing**, «levigatura eccessiva»: a forza di fare la media con i
vicini, si cancellano le differenze che si volevano cogliere.

L'oversmoothing non è l'unica ragione per cui le pile di molti strati danno
cattivi risultati: una pila alta è anche più difficile da addestrare.
Aiuta però a capire perché, per classificare i nodi di grafi come quello
delle citazioni, di solito ci si ferma a due o tre strati. Per andare più in
profondità servono scorciatoie che portino avanti anche lo stato precedente,
prese dalle reti per immagini, che impilano centinaia di strati: con queste
scorciatoie si è arrivati a cinquantasei strati, su nuvole di punti, ma si
tratta di eccezioni costruite apposta.

Un secondo problema è di segno opposto, e riguarda l'informazione che si trova
lontano, a molti passi di distanza. Qui il vincolo è la capienza: ogni volta
che il giro si allarga di un passo, i nodi che devono farsi sentire
raddoppiano, triplicano, decuplicano, ma la fila di numeri su cui il nodo
scrive ciò che ha sentito ha sempre la stessa lunghezza. Il problema si aggrava
se due parti del grafo sono unite da un solo arco: tutto ciò che l'una ha da
dire all'altra deve passare da quell'arco, che fa da imbuto, e più lontano si
va più l'imbuto si stringe. Questo schiacciamento dell'informazione lontana si
chiama **over-squashing**. I due problemi formano una tenaglia: [per sentire
chi sta lontano servirebbero più giri, ma i giri in più sono quelli che
cancellano le differenze]{.pt-matita}.

Si aggiungono la difficoltà di lavorare su grafi con miliardi di archi e il
fatto che quasi tutte le GNN danno per scontato che i nodi collegati si
somiglino, come gli amici che hanno gusti simili. Dove vale il contrario, e chi
è collegato è *diverso*, possono funzionare peggio di un modello che non guarda
affatto il grafo.

`````

`````{tab} Superiore

- **Oversmoothing.** Li, Han e Wu {cite}`li2018deeper` mostrano che uno strato
  GCN è, in sostanza, un passo di *smoothing* laplaciano: iterandolo molte
  volte, le feature dei nodi convergono verso un punto fisso in cui i nodi
  differiscono solo per un fattore legato al grado, e a parità di grado
  diventano di fatto indistinguibili. La derivazione spettrale della sezione
  sul message passing rende il meccanismo esplicito. $\hat{\mathbf{A}}$ ha
  autovalori in $(-1,1]$, perché i cappi escludono il $-1$, e su un grafo
  connesso il massimo, $1$, compare una volta sola; quindi $\hat{\mathbf{A}}^K$
  spegne tutte le componenti tranne quella lungo l'autovettore dominante, che è
  $\tilde{\mathbf{D}}^{1/2}\mathbf{1}$: a ogni nodo resta un vettore comune,
  moltiplicato per la radice del proprio grado. Ne segue che, senza
  accorgimenti, oltre pochi strati l'oversmoothing contribuisce al calo di
  accuratezza. Non ne è però la sola causa, perché anche il gradiente che
  svanisce rende difficile addestrare una pila profonda. L'oversmoothing si
  misura con l'energia di Dirichlet normalizzata della sezione sul message
  passing, che tende a zero. Tre rimedi affrontano il problema in modi diversi.

  **Highway GCN** {cite}`rahimi2018semi` introduce in ogni strato un *gate* che
  decide quanta parte del vecchio stato lasciar passare accanto al nuovo; negli
  esperimenti degli autori le prestazioni migliorano di poco fino a tre strati
  e poi restano quasi ferme. **Jumping Knowledge Network**
  {cite}`xu2018jumping` parte da un'osservazione diversa: nodi diversi
  richiedono campi recettivi diversi (un hub satura in due salti, un nodo
  periferico no). Per questo, invece di prendere l'uscita dell'ultimo strato,
  conserva le uscite di tutti gli strati e le combina in un passo finale, per
  concatenazione, per massimo elemento per elemento o con un'attenzione fra gli
  strati. La concatenazione, con pesi uguali per tutti i nodi, sceglie un'unica
  profondità per l'intero grafo, mentre nelle altre due forme è il modello a
  scegliere la profondità nodo per nodo. **DeepGCN** {cite}`li2019deepgcns`
  riprende senza modifiche le connessioni residue e quelle dense di ResNet e
  DenseNet, per contrastare i gradienti che svaniscono. Vi aggiunge un vicinato
  dilatato, in cui si prendono i vicini saltandone alcuni, per allargare il
  campo recettivo senza aggiungere strati, e con questa combinazione gli autori
  arrivano a 56 strati su nuvole di punti. Si tratta però di eccezioni
  costruite apposta: senza quegli accorgimenti il limite pratico alla
  profondità rimane.
- **Over-squashing.** Alon e Yahav {cite}`alon2021bottleneck` osservano che il
  campo recettivo di un nodo cresce esponenzialmente con il numero di strati,
  mentre il vettore che lo riassume ha dimensione fissa: l'informazione che
  proviene da nodi distanti viene «schiacciata» attraverso colli di bottiglia
  topologici, e i compiti a lungo raggio ne risentono. Profondità e
  portata sono così in tensione: [servirebbero più strati per raggiungere nodi
  lontani, ma più strati innescano l'oversmoothing]{.pt-matita}.

  La versione misurabile del fenomeno è di Topping e colleghi. Consideriamo una
  MPNN che pesa i messaggi dei vicini con $\hat{\mathbf{A}}$, l'adiacenza
  normalizzata con i cappi, e supponiamo che le derivate delle funzioni di
  messaggio e di aggiornamento siano limitate da due costanti $c_1$ e $c_2$.
  Allora la sensibilità dello stato di $v$ alla feature di un nodo $u$ a
  distanza $K$ soddisfa $\big\lVert \partial \mathbf{h}_v^{(K)} / \partial
  \mathbf{x}_u \big\rVert \le (c_1 c_2)^K \big(\hat{\mathbf{A}}^K\big)_{vu}$, e
  l'elemento di $\hat{\mathbf{A}}^K$ che compare a destra è piccolo quando i
  cammini più brevi fra i due nodi sono pochi, o attraversano nodi con molti
  vicini, come accade a due gruppi uniti da un solo arco. A partire da questo
  limite gli autori definiscono una curvatura degli archi, la *Balanced
  Forman*, che individua i colli di bottiglia, e un *rewiring* che aggiunge
  archi dove la curvatura è più negativa {cite}`topping2022oversquashing`.
- **Scalabilità.** Il campionamento di GraphSAGE e PinSage riduce il costo, ma
  l'addestramento su grafi con miliardi di nodi e di archi resta un problema
  aperto di progettazione dei sistemi, e non solo dei modelli.
- **Eterofilia.** Molte GNN presuppongono l’**omofilia**, cioè che i nodi
  collegati abbiano etichette simili, una proprietà che l'aggregazione dei
  vicini sfrutta implicitamente. Sui grafi eterofili, dove i nodi collegati
  tendono a differire, Zhu e colleghi (2020) trovano che le architetture
  standard fanno peggio di un percettrone multistrato che ignora la struttura,
  e propongono tre accorgimenti che ne migliorano molto l'accuratezza: tenere
  separati lo stato del nodo e quello dei vicini, considerare anche i vicini a
  due salti e combinare le uscite degli strati intermedi {cite}`zhu2020beyond`.

`````

La forma tipica dell'over-squashing si disegna con poche linee
({numref}`fig-collo-di-bottiglia`): due gruppi di nodi fitti di collegamenti,
uniti da un solo passaggio.

```{figure} ../figures/collo-di-bottiglia.svg
:name: fig-collo-di-bottiglia
:alt: "Due gruppi di cinque nodi, ognuno collegato al proprio interno, uniti da un solo arco, il ponte, che ha la curvatura più negativa del grafo (−1,2). Il nodo u sta a sinistra e v a destra, a 3 passi. Un arco tratteggiato, aggiunto dal rewiring accanto al ponte, apre una seconda strada e fa crescere il limite sulla sensibilità di v a u da 5,6 · 10⁻³ a 1,1 · 10⁻²."
:width: 100%

Due gruppi di cinque nodi uniti da un ponte. Il ponte ha la curvatura più
negativa del grafo, e il limite sulla sensibilità di v a u è piccolo. Un arco
aggiunto accanto al ponte, come fa il rewiring, apre una seconda strada e fa
crescere il limite.
```

## Graph Transformer: togliere il vincolo del vicinato

Fra i limiti delle GNN, l'over-squashing dipende dalla struttura del grafo: il
message passing mette in comunicazione soltanto i nodi collegati, quindi
l'informazione lontana deve attraversare molti strati e si strozza nei
passaggi obbligati. Viene naturale chiedersi che cosa succeda se si toglie
questo vincolo e si lascia che ogni nodo comunichi con tutti gli altri. La
risposta arriva dai {doc}`Transformer </Transformers/overview>`, ed è meno
favorevole di quanto si racconti di solito.

[Togliere il vincolo del vicinato agisce sia sull'over-squashing sia
sull'oversmoothing, ma non allo stesso modo]{.pt-matita}. Dell'over-squashing
sparisce la componente che dipende dalla forma del grafo: se ogni nodo comunica
con ogni altro, ogni coppia di nodi è a un passo di distanza e non ci sono più
passaggi stretti da attraversare. Resta invece la componente di capienza,
perché ciò che dicono gli altri nodi deve comunque essere contenuto in un
vettore di lunghezza fissa. L’oversmoothing, al contrario, resta per intero,
perché nasce dalla media che a ogni strato si calcola con i vicini e non dalla
distanza fra i nodi. Se i vicini diventano tutti i nodi e l'attenzione li pesa
allo stesso modo, la media cancella le differenze in un solo passo.
Un'attenzione appresa, da sola, non basta a evitare l'oversmoothing: a
frenarlo, senza eliminarlo, sono le connessioni residue e gli strati densi di
un Transformer.

`````{tab} Elementare

L'attenzione dei Transformer è, di fatto, un passaparola su un grafo completo,
in cui ogni parola parla con tutte le altre. Per un grafo, allora, la strada
sembra ovvia: si applica un Transformer, e ogni nodo parlerà con ogni altro
senza aspettare che il messaggio faccia il giro lungo gli archi. Gli imbuti
spariscono, ma la fila di numeri su cui ogni nodo scrive ciò che ha sentito
resta lunga come prima, e adesso deve riassumere le voci di tutti.

Il primo problema è il costo: con un milione di nodi, i messaggi da calcolare a
ogni giro sono mille miliardi, un milione per un milione. Per una molecola
di cinquanta atomi va benissimo, per una rete sociale no.

C'è poi un problema più grave: se tutti parlano con tutti, il grafo non conta
più niente. Un Transformer che riceve soltanto l'elenco dei nodi dà lo stesso
risultato con qualunque insieme di archi, e anche senza nessun arco: insieme
agli imbuti sparisce anche l'informazione che gli archi portavano. Ai
Transformer era già successo con le frasi, perché l'attenzione non sa in che
ordine stiano le parole, e là si rimediò dando a ogni posizione una firma fatta
di onde. Per un grafo serve una firma che dica a ogni nodo dove si trova nel
grafo.

Queste firme esistono già. Sono le configurazioni di numeri sui nodi che nella
sezione sul message passing abbiamo chiamato le frequenze del grafo, dalla più
liscia alla più agitata, e il loro nome tecnico è autovettori del laplaciano.
La prima, tolta quella che ha quasi lo stesso valore dappertutto, dice
all'incirca «da che parte del grafo stai», le successive lo dicono con un
dettaglio via via più fine. Nessuno le sceglie a mano: si ricavano dalla forma
del grafo.

Su una fila di nodi, il grafo più semplice che esista, queste configurazioni
sono onde, dalla più lenta alla più rapida, come le onde con cui i Transformer
segnano la posizione delle parole. Le onde del grafo e quelle dei Transformer
sono imparentate, ma non coincidono: si costruiscono in modi diversi, e le une
non si ottengono dalle altre. In comune resta l'idea di segnare una posizione
con onde di frequenza crescente, che sul grafo vale per una forma qualunque e
non solo per una fila.

La struttura del grafo si può restituire anche in un secondo modo, senza
firmare i nodi: si dice all'attenzione quanti passi separano due nodi, perché
ne tenga conto. Le due soluzioni non si escludono, e si possono anche
affiancare al passaparola fra vicini: questo cura ciò che succede vicino,
l'attenzione di tutti con tutti ciò che arriva da lontano. Quando le reti
a passaparola sono state regolate con la stessa cura dei Transformer, il loro
svantaggio sui compiti in cui l'informazione sta lontana è sparito su diversi
banchi di prova: il vicinato, dunque, era un aiuto e non un difetto da
togliere.

`````

`````{tab} Superiore

Un Graph Transformer sostituisce l'aggregazione sui vicini con un'attenzione su
tutte le coppie di nodi. Il beneficio è topologico: ogni nodo raggiunge ogni
altro in un solo passo, quindi il collo di bottiglia dei cammini stretti
sparisce, e per avere portata non serve più la profondità. Non sparisce invece
il vincolo di capienza, su cui Alon e Yahav fondano la loro definizione
dell'over-squashing: gli $N$ contributi finiscono comunque in un vettore di
dimensione fissa, e con un'attenzione diffusa ciascun nodo lontano pesa circa
$1/N$. Inoltre il vantaggio misurato sui compiti a lungo raggio è più piccolo
di quanto sembrasse. Ripetendo gli esperimenti del Long Range Graph Benchmark
con MPNN messe a punto con la stessa cura dei Graph Transformer, Tönshoff e
colleghi trovano che su diversi insiemi di dati il divario si chiude del tutto
{cite}`tonshoff2024where`.

Per l'oversmoothing con un'attenzione appresa il risultato è di Dong,
Cordonnier e Loukas: una pila di strati di sola self-attention, senza
connessioni residue né MLP, porta le rappresentazioni verso una matrice di
rango uno con velocità doppiamente esponenziale nella profondità, e a frenare
questa convergenza sono i residui e gli MLP {cite}`dong2021attention`.

Il caso limite in cui l'attenzione pesa tutti i nodi allo stesso modo si
tratta in una riga, e dà l'intuizione. Su un grafo completo con i cappi
l'adiacenza $\tilde{\mathbf{A}}$ è $\mathbf{J}$, la matrice fatta di soli uno,
tutti i gradi valgono $N$ e quindi
$\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}
\tilde{\mathbf{D}}^{-1/2} = \mathbf{J}/N$, il cui spettro è $1$ una volta e $0$
le altre $N-1$ volte. Il secondo autovalore è zero, e un solo passo porta tutti
i nodi allo stesso valore. Sulla catena di quattro nodi della sezione sul
message passing lo stesso autovalore valeva $0{,}729$, e servivano decine
di passi. Più il grafo è connesso, più il collasso è rapido, e il grafo
completo è il caso estremo.

Il costo dell'attenzione piena è strutturale quanto il beneficio: cresce come
$O(N^2)$ nel numero di nodi, e su un grafo con milioni di nodi non è
praticabile senza le stesse approssimazioni sparse viste nel capitolo sui
Transformer. Con quelle approssimazioni si torna, di fatto, a un grafo: là
erano descritte proprio come la sparsificazione di un grafo.

Il problema più grave è che l'attenzione piena non riceve $\mathbf{A}$ in
ingresso: l'uscita di ciascun nodo dipende soltanto dalla sua feature e dal
multinsieme delle feature di tutti i nodi, e quindi è la stessa qualunque siano
gli archi, anche se non ce ne fosse nessuno. Senza informazione aggiuntiva il
modello non distingue un anello da una stella. Sarebbe un errore attribuire
questa cecità all'invarianza rispetto alle permutazioni, che è un'altra cosa: è
la proprietà *desiderabile* già incontrata, e anche una GNN è equivariante
rispetto alle permutazioni senza essere affatto cieca alla topologia. Le
simmetrie in gioco sono due, e diverse: la GNN è equivariante rispetto alle
permutazioni che riordinano $(\mathbf{A}, \mathbf{X})$ insieme; il Transformer
senza informazione sul grafo lo è rispetto a quelle che riordinano $\mathbf{X}$
da sola, qualunque cosa faccia $\mathbf{A}$. Questa seconda simmetria è molto
più grande, e imporla costringe la funzione a ignorare quali nodi $\mathbf{A}$
collega. Più che di un difetto di simmetria si tratta di un'informazione che
non entra nel modello, e che si deve reiniettare. Le strade per farlo sono due,
le stesse già descritte nel capitolo sui Transformer.

La prima strada è una codifica posizionale. Si calcolano i primi $k$
autovettori non banali del laplaciano normalizzato $\mathbf{L} =
\mathbf{U}\boldsymbol{\Lambda} \mathbf{U}^\top$, e si prende la riga $i$-esima
di $\mathbf{U}_{:,1:k}$ (le colonne si contano da zero, così che quella banale
resti fuori) come firma del nodo $i$, che indichiamo con $\mathbf{p}_i$. La
costruzione viene dal lavoro di Dwivedi e colleghi che ha riunito i banchi di
prova per le GNN {cite}`dwivedi2020benchmarking`, e riprende le *laplacian
eigenmaps* della riduzione di dimensionalità. Nel Graph Transformer di Dwivedi
e Bresson {cite}`dwivedi2020generalization` la firma non si concatena alle
feature del nodo, ma vi si somma dopo una proiezione lineare: prima si calcola
$\mathbf{p}_i^0 = \mathbf{C}^0\mathbf{p}_i + \mathbf{c}^0$, con $\mathbf{C}^0
\in \mathbb{R}^{d \times k}$, e poi $\mathbf{h}_i^0 = \hat{\mathbf{h}}_i^0 +
\mathbf{p}_i^0$. La proiezione serve perché $k$ e $d$ non coincidono. È la
stessa operazione che il capitolo sui Transformer descrive per la codifica
sinusoidale, dove la firma della posizione si somma all'embedding del token
invece di affiancarsi a esso. Diverse implementazioni successive, invece, la
concatenano. Nel modello di Dwivedi e Bresson la codifica entra soltanto nello
strato d'ingresso, non negli strati intermedi.

La giustificazione sta nelle frequenze del grafo: gli autovettori sono i modi
di variazione del grafo, ordinati per frequenza, e su un grafo a catena sono
sinusoidi. È in questo senso che la costruzione spettrale generalizza a un
grafo qualunque l'idea della codifica posizionale sinusoidale, come sostengono
gli autori («*naturally generalize*»).

La generalizzazione non è però un'identità, e le due famiglie differiscono in
modi misurabili. Le frequenze degli autovettori della catena sono $\pi k/N$ per
il laplaciano $\mathbf{D} - \mathbf{A}$ e $\pi k/(N-1)$ per quello
normalizzato, spaziate linearmente e legate alla lunghezza $N$, mentre quelle
di Vaswani sono $10000^{-2i/d}$, geometriche e indipendenti dalla lunghezza.
Vaswani e colleghi le scelsero così sperando che il modello potesse estrapolare
a sequenze più lunghe di quelle viste in addestramento, ma le misure successive
non lo hanno confermato: con la codifica sinusoidale la perplessità peggiora
già poco oltre la lunghezza di addestramento {cite}`press2022train`. Sulla
catena, poi, gli autovettori sono soli coseni, mentre la codifica sinusoidale
accoppia un seno e un coseno per ogni frequenza. Infine un autovettore è
definito a meno del segno, mentre una colonna della codifica posizionale no.

Restano due avvertenze pratiche. La prima riguarda l'ambiguità degli
autovettori: sono definiti a meno del segno ($-\mathbf{u}$ è altrettanto
valido) e, se l'autovalore è ripetuto, a meno di una rotazione dentro
l'autospazio. Al segno si rimedia campionandolo a caso durante l'addestramento,
così che il modello impari a non dipenderne; alla rotazione, che ammette
infinite basi, questo rimedio non basta, e servono architetture costruite
apposta. La seconda riguarda il costo: la decomposizione completa richiede
$O(N^3)$, quindi ci si limita ai primi $k$ autovettori, che su una matrice
sparsa costano molto meno, e li si calcola una volta sola, in preprocessing.

Esistono anche firme prive di questa ambiguità. La più semplice è la
*random-walk positional encoding* di Dwivedi e colleghi, che assegna a ogni
nodo le probabilità di tornare al punto di partenza con un cammino casuale di
$1, 2, \dots, k$ passi, $\mathbf{p}_i = \big(R_{ii}, (\mathbf{R}^2)_{ii},
\dots, (\mathbf{R}^k)_{ii}\big)$ con $\mathbf{R} = \mathbf{A}\mathbf{D}^{-1}$.
Le componenti sono probabilità e non direzioni, quindi non hanno un segno né
rotazioni da fissare {cite}`dwivedi2022graph`. Il limite è che due nodi con lo
stesso intorno fino a $k$ passi ricevono la stessa firma.

La seconda strada è il **bias di attenzione**: invece di aggiungere qualcosa
ai nodi, si modifica il punteggio di attenzione fra due nodi in funzione della
loro relazione. È la scelta di **Graphormer** {cite}`ying2021transformers`, che
somma ai logit un termine appreso, dipendente dalla distanza fra i due nodi sul
grafo, e un termine relativo agli archi lungo il cammino più breve; il grado
entra separatamente, sommato alle feature d'ingresso di ciascun nodo.
Formalmente si tratta di una variante dell'attenzione relativa, la stessa
famiglia di idee delle codifiche posizionali relative sulle sequenze, e gli
autori mostrano che con questi accorgimenti molte GNN classiche diventano casi
particolari del modello.

Le due strade non si escludono, e lo schema GPS di Rampášek e colleghi (2022)
le combina con un ramo di message passing affiancato all'attenzione globale,
perché il primo curi la struttura locale e la seconda la portata
{cite}`rampasek2022recipe`. Il vicinato non era un difetto da
rimuovere, ma un *prior* utile; quanto serva il canale dedicato
all'informazione lontana, dopo la rivalutazione di Tönshoff e colleghi, è meno
chiaro di quanto sembrasse.

`````

Su una catena di nodi, che è una sequenza scritta in forma di grafo, si possono
verificare una alla volta due affermazioni che è facile confondere fra loro:
che gli autovettori del laplaciano sono onde ordinate per frequenza, e che non
sono le stesse onde della codifica posizionale dei Transformer.

```python
import numpy as np

N = 16
# grafo a catena: 0-1-2-...-15. È una sequenza travestita da grafo.
A = np.diag(np.ones(N - 1), 1) + np.diag(np.ones(N - 1), -1)
d = A.sum(1)
L = np.eye(N) - A / np.sqrt(np.outer(d, d))          # laplaciano normalizzato
val, vec = np.linalg.eigh(L)

# 1. i primi autovettori non banali sono coseni, di frequenza crescente
t = np.arange(N)
for k in (1, 2, 3):
    onda = np.cos(np.pi * k * (t + 0.5) / N)
    onda /= np.linalg.norm(onda)
    print(f"autovettore {k}: |somiglianza| con cos(pi*{k}*(n+0.5)/N) = "
          f"{abs(vec[:, k] @ onda):.4f}   (autovalore {val[k]:.3f})")

# lo stesso con il laplaciano che non pesa i nodi per il grado
vec_np = np.linalg.eigh(np.diag(d) - A)[1]
for k in (1, 2, 3):
    onda = np.cos(np.pi * k * (t + 0.5) / N)
    onda /= np.linalg.norm(onda)
    print(f"  con L = D - A, autovettore {k}: {abs(vec_np[:, k] @ onda):.4f}")

print("\ngli autovalori crescono:", np.round(val[:5], 3))
# l'ambiguità di segno: -v è un autovettore altrettanto valido
print("il segno è arbitrario: -v risolve la stessa equazione ->",
      np.allclose(L @ (-vec[:, 1]), val[1] * (-vec[:, 1])))

# 2. ma non sono la codifica posizionale del Transformer: confrontiamole
d_model = 16
omega = 10000.0 ** (-2 * np.arange(d_model // 2) / d_model)
PE = np.concatenate([np.sin(np.outer(t, omega)), np.cos(np.outer(t, omega))], axis=1)
PE = PE / np.linalg.norm(PE, axis=0)
S = abs(PE.T @ vec)              # ogni colonna di PE contro ogni autovettore

print("\nfrequenze dei coseni (pi*k/N):       ", np.round(np.pi * np.arange(1, 5) / N, 3))
print("frequenze di Vaswani (10000^-2i/d):  ", np.round(omega[:4], 3))
print("colonne di PE piu' simili all'autovettore banale u0:",
      int((S.argmax(1) == 0).sum()), "su", PE.shape[1])
print(f"massima somiglianza con un autovettore non banale: {S[:, 1:].max():.3f}")
```

```text
autovettore 1: |somiglianza| con cos(pi*1*(n+0.5)/N) = 0.9891   (autovalore 0.022)
autovettore 2: |somiglianza| con cos(pi*2*(n+0.5)/N) = 0.9851   (autovalore 0.086)
autovettore 3: |somiglianza| con cos(pi*3*(n+0.5)/N) = 0.9785   (autovalore 0.191)
  con L = D - A, autovettore 1: 1.0000
  con L = D - A, autovettore 2: 1.0000
  con L = D - A, autovettore 3: 1.0000

gli autovalori crescono: [0.    0.022 0.086 0.191 0.331]
il segno è arbitrario: -v risolve la stessa equazione -> True

frequenze dei coseni (pi*k/N):        [0.196 0.393 0.589 0.785]
frequenze di Vaswani (10000^-2i/d):   [1.    0.316 0.1   0.032]
colonne di PE piu' simili all'autovettore banale u0: 12 su 16
massima somiglianza con un autovettore non banale: 0.916
```

Il confronto con i coseni dà $0{,}9891$, $0{,}9851$ e $0{,}9785$. Sono tre
misure di somiglianza, e il valore $1$ significherebbe «la stessa identica
onda». I primi tre autovettori del laplaciano di una catena sono dunque i primi
tre coseni, e gli autovalori crescono con la frequenza, come prevede la lettura
spettrale. Che le somiglianze non arrivino a $1{,}0000$ ha una ragione precisa,
e non dipende dal rumore numerico. Il laplaciano usato qui, quello
normalizzato, pesa ogni nodo per il numero dei suoi vicini, e i due nodi agli
estremi della catena ne hanno uno invece di due: questo deforma leggermente
l'onda ai bordi e ne alza di poco la frequenza, da $\pi k/N$ a $\pi k/(N-1)$.
Con il laplaciano che non pesa i nodi, $\mathbf{L} = \mathbf{D} - \mathbf{A}$,
la corrispondenza è esatta: $1{,}0000$ su tutti e tre gli autovettori.

Il confronto con la codifica del Transformer mostra dove la parentela si ferma.
Le frequenze dei coseni di confronto, che sono quelle esatte di $\mathbf{D} -
\mathbf{A}$, valgono $0{,}196$, $0{,}393$, $0{,}589$, $0{,}785$: crescono a
passo costante, e il passo è $\pi/N$ (per il laplaciano normalizzato
$\pi/(N-1)$), che dipende dalla lunghezza della catena. Le frequenze scelte nel
lavoro che ha introdotto i Transformer {cite}`vaswani2017attention` cominciano
invece con $1{,}000$, $0{,}316$, $0{,}100$, $0{,}032$ (le prime quattro delle
otto usate): calano geometricamente e non dipendono da $N$, tanto che su una
finestra di sedici posizioni le più basse sono così lente da risultare quasi
piatte. Di conseguenza dodici colonne su sedici della codifica del Transformer
somigliano soprattutto all'autovettore *banale*, quello a frequenza zero, e
nessuna coincide con un autovettore vero, perché la somiglianza migliore si
ferma a $0{,}916$. Sono dunque due famiglie di onde su una linea, ordinate per
frequenza ma costruite in due modi diversi.

Il controllo sul segno conferma l'ambiguità: la stessa equazione è soddisfatta
da $\mathbf{u}$ e da $-\mathbf{u}$, e nessuna delle due soluzioni è «quella
giusta». Chi usa queste firme come codifica posizionale deve tenerne conto, e
per questo durante l'addestramento se ne campiona il segno a caso.

## L'ecosistema, e dove andare da qui

Due librerie coprono la maggior parte dei casi: PyTorch Geometric (PyG, quella
usata negli esempi) e la Deep Graph Library (DGL). Entrambe si appoggiano a
PyTorch e offrono uno strato già pronto per ciascuno dei modelli visti finora
(`GCNConv` per la GCN, `SAGEConv` per GraphSAGE, `GATConv` per la GAT,
`GINConv` per la variante che somma i vicini), gli strumenti per campionare i
vicini e decine di raccolte di dati su cui fare prove. Oggi scrivere una GNN
richiede poche righe di codice, come ormai accade per una rete convoluzionale.

L'attenzione che nella GAT pesa i vicini di un nodo è parente stretta di quella
dei Transformer, e questo legame dice qualcosa di più generale: le reti su
grafo non sono un campo isolato. Sono il punto in cui convoluzione, attenzione
e apprendimento di rappresentazioni si ritrovano, e si ritrovano per una
ragione precisa: [ciascuna di esse nasce dall'elenco delle trasformazioni che
si possono applicare al dato senza cambiarne il significato]{.pt-matita}. Per
un'immagine una di queste trasformazioni è lo spostamento, per un grafo il
riordino dei nodi, e a un elenco diverso corrisponde una rete diversa.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- GraphSAGE si addestra guardando ogni volta un nodo con i suoi dintorni, e
  così impara una ricetta che vale anche per chi non c'era durante
  l'addestramento (l'utente iscritto stamattina) e per reti diverse: è il modo
  induttivo. Invece di ascoltare tutti i vicini, ne estrae a caso un numero
  fisso, come un sondaggio a campione in un quartiere.
- La GAT passa l'evidenziatore sui vicini: prima decide, vicino per vicino,
  quanto pesarlo (a ciascuno un voto fra 0 e 1, con i voti che sommano a 1),
  poi calcola la media pesata con quei voti, che nessuno scrive a mano: la
  rete li ricava guardando il nodo e il vicino, e con l'addestramento impara
  come farlo. È l'attenzione dei Transformer con un altro modo di
  assegnare i voti, e con una differenza: là ogni parola guarda tutte le
  altre, qui ogni nodo guarda soltanto i vicini a cui è collegato.
- Per una risposta sull’intero grafo («questa molecola è tossica?») i valori di
  tutti i nodi vanno ridotti a uno solo, come si ricava il voto di una squadra
  dai voti dei giocatori: sommandoli, facendone la media o prendendo il
  massimo. La somma è la scelta più fine, perché è l'unica che tiene conto di
  quanti sono i nodi (tre atomi da $7$ fanno $21$, sei ne fanno $42$, e la
  media dà $7$ per tutte e due le molecole). Nemmeno la somma, però, distingue
  tutto: un anello di sei atomi e due triangoli separati restano
  indistinguibili per qualunque rete a passaparola.
- Applicazioni reali: farmaci (halicin, 2020), raccomandazione (PinSage
  di Pinterest, 2018), rilevamento frodi, tempi di percorrenza in Google Maps
  (DeepMind, 2020–21), simulazioni di fluidi e previsioni meteo.
- Limiti aperti: troppi strati rendono i nodi sempre più simili, fino a
  renderli indistinguibili (oversmoothing); l'informazione che sta lontana si
  perde passando per imbuti stretti (over-squashing); i grafi con miliardi di
  collegamenti restano costosi da addestrare; e quasi tutte queste reti danno
  per scontato che i nodi collegati si somiglino, come gli amici con gusti
  simili, e nelle reti in cui vale il contrario possono funzionare peggio di un
  modello che non guarda affatto il grafo. Per classificare i nodi di grafi
  come quello delle citazioni ci si ferma di solito a due o tre strati: con più
  strati i nodi diventano troppo simili, e una pila alta è anche più difficile
  da addestrare.
- I Graph Transformer tolgono il vincolo del vicinato e lasciano parlare ogni
  nodo con ogni altro. Così spariscono gli imbuti per cui l'informazione
  lontana doveva passare, anche se ogni nodo deve ancora riassumere le voci di
  tutti in una fila di numeri di lunghezza fissa. La somiglianza crescente fra
  i nodi, invece, resta, e con un'attenzione che pesa tutti allo stesso modo
  arriva in un passo solo. In più il grafo smette di contare, perché un modello
  che collega tutti con tutti non guarda mai chi sia collegato a chi. La
  struttura va restituita assegnando a ogni nodo una firma che dica dove si
  trova nel grafo: sono le configurazioni di numeri chiamate frequenze del
  grafo (gli autovettori del laplaciano), che su una fila di nodi sono onde di
  frequenza crescente, imparentate con quelle con cui i Transformer segnano la
  posizione delle parole ma diverse da esse. In alternativa si può dire al
  modello quanti passi separano due nodi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- GraphSAGE rende la GNN induttiva, perché impara *funzioni* di aggregazione e
  non embedding fissi, e così generalizza a nodi e grafi mai visti. La rende
  anche scalabile, perché campiona un sottoinsieme di vicini a ogni strato.
  Gli aggregatori proposti sono mean, pool (max) e LSTM.
- La GAT pesa i vicini con l’attenzione: i coefficienti $\alpha_{ij}$ non sono
  parametri, ma si calcolano dalle feature dei due nodi con pesi appresi e si
  normalizzano con una softmax sul vicinato ($\sum_j \alpha_{ij}=1$); si usano
  più teste in parallelo. Ha la struttura della self-attention dei
  Transformer (pesi softmax, media pesata), applicata a un grafo qualunque
  anziché completo, ma calcola il punteggio con una piccola rete e non ha una
  proiezione separata per i *value*.
- I compiti a livello di grafo richiedono un readout (somma, media, massimo).
  La somma è la più espressiva perché conserva la molteplicità dei nodi, e
  GIN la usa per eguagliare il test 1-WL di Weisfeiler–Lehman, che è il tetto
  del potere espressivo di una GNN a message passing. Il teorema richiede però
  tre iniettività (aggregazione, combinazione, readout), abbastanza strati e
  feature provenienti da un insieme numerabile; e quel tetto è
  un'euristica incompleta, che ad esempio non distingue un ciclo di sei nodi da
  due triangoli.
- Applicazioni reali: farmaci (halicin, 2020), raccomandazione (PinSage,
  Pinterest 2018), rilevamento frodi, tempi di percorrenza in Google Maps
  (DeepMind, 2020–21), simulazioni fisiche e meteo.
- Limiti aperti: oversmoothing (troppi strati → nodi indistinguibili),
  over-squashing (informazione lontana schiacciata), scalabilità, eterofilia.
  Senza residui e connessioni fra strati, per la classificazione dei nodi
  convengono due o tre strati, perché oltre si sommano gli effetti
  dell'oversmoothing e dei gradienti che svaniscono; con quegli accorgimenti
  si arriva a decine di strati (56 in DeepGCN), ma si tratta di eccezioni.
- Un Graph Transformer sostituisce l'aggregazione sui vicini con l'attenzione
  su tutte le coppie, e ogni nodo raggiunge ogni altro in un passo. Questo
  elimina il collo di bottiglia topologico dell'over-squashing, ma non quello
  di capienza, e non elimina l'oversmoothing: con un'attenzione uniforme sul
  grafo completo il collasso si compie in un passo, perché lì il secondo
  autovalore di $\hat{\mathbf{A}}$ vale zero, contro lo $0{,}729$ della catena
  a quattro nodi. In cambio il costo è $O(N^2)$ e la topologia si perde, perché
  l'attenzione piena non riceve $\mathbf{A}$ in ingresso. La struttura si
  reinietta come codifica posizionale, con i primi autovettori del laplaciano,
  sommati alle feature dopo una proiezione lineare e solo allo strato
  d'ingresso, e definiti a meno del segno, che in addestramento si campiona;
  oppure come bias di attenzione dipendente dalla distanza sul grafo
  (Graphormer). Sulla catena quegli autovettori sono sinusoidi, e in questo
  senso la costruzione generalizza la codifica sinusoidale a un grafo
  qualunque; non la contiene però come caso particolare, perché le frequenze
  sono multipli di $\pi/N$ (o di $\pi/(N-1)$, con il laplaciano normalizzato) e
  non $10000^{-2i/d}$. Lo schema GPS tiene insieme i due canali, il message
  passing per l'informazione locale e l'attenzione per quella lontana; con MPNN
  messe a punto con la stessa cura, però, il vantaggio sul Long Range Graph
  Benchmark si annulla in diversi insiemi di dati (Tönshoff e colleghi, 2024).
```

`````

Il grafo è ormai un modo di guardare i dati, più che un loro caso particolare.
Ogni volta che i dati sono fatti di oggetti collegati ad altri oggetti, la
domanda «che cosa dicono di questo nodo i suoi vicini?» contiene già metà della
risposta. Il {doc}`capitolo sui sistemi di
raccomandazione </SistemiRaccomandazione/overview>` parte da un problema più
antico delle reti su grafo, prevedere i voti in una tabella di utenti e
film, e solo più avanti {doc}`riscrive quella tabella come grafo
bipartito </SistemiRaccomandazione/raccomandazione-neurale>`, il grafo di chi
ha guardato che cosa. Lì il compito prende una forma che ormai sai
riconoscere: prevedere quali collegamenti mancano.
