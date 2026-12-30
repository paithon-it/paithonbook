---
titolo_ricerca: "Mixture of Experts: più parametri, stesso conto"
descrizione: "Come un modello con molti blocchi ne attiva pochi per ogni token:
  il router che sceglie, il rischio di collasso e dove si sposta il costo."
---
# Mixture of Experts: più parametri, stesso conto

Per rispondere a una domanda non si legge un'enciclopedia in trenta volumi
dalla prima pagina all'ultima: si consulta l'indice, si prende il volume
giusto, e gli altri ventinove restano sullo scaffale. Possedere una conoscenza
e consultarla hanno dunque due costi distinti: lo scaffale deve ospitare tutti
i volumi, mentre la lettura ne riguarda uno solo.

Il Transformer descritto nella {doc}`sezione sull'architettura <architettura>`
si comporta in modo opposto: ogni token attraversa tutti i parametri
dell'attenzione e della rete feed-forward di ogni strato, dal primo all'ultimo,
senza saltarne nessuno. La passata in avanti richiede circa due operazioni per
parametro e per token, a cui si aggiunge un termine dell'attenzione che cresce
con la lunghezza del contesto {cite}`kaplan2020scaling`. Di conseguenza, se i
parametri raddoppiano, raddoppia anche il costo di ogni token, sia in
addestramento sia in generazione.

Le leggi di scala della {doc}`sezione sui grandi modelli linguistici <llm>`
spiegano perché si vorrebbe comunque far crescere il modello: la loss di un
modello di linguaggio diminuisce come una legge di potenza al crescere dei
parametri, dei dati e del calcolo, finché nessuno dei tre fa da collo di
bottiglia agli altri {cite}`kaplan2020scaling` {cite}`hoffmann2022training`.
Il costo di ogni token, però, cresce di pari passo con il modello.

Ci si chiede allora se le due grandezze si possano separare, cioè se un
modello possa avere molti parametri, e quindi una grande capacità, e
richiedere comunque poco calcolo per ogni token. La risposta è la **miscela di
esperti** (*mixture of experts*), ed è la ragione per cui di alcuni modelli si
dichiarano due numeri di parametri, uno totale e uno attivo. Il costo, però,
non sparisce: si sposta dal calcolo alla memoria e alla comunicazione.

## Molti blocchi al posto di uno

Conviene risparmiare calcolo dove se ne fa di più. Nella sezione
sull'architettura ogni strato del Transformer alterna due blocchi:
l'attenzione, in cui i token si scambiano informazione, e la rete
feed-forward (FFN), in cui ogni token viene rielaborato per conto suo. La FFN
è la parte più semplice dello strato, eppure ne contiene due terzi dei
parametri. Lo si verifica subito contando le matrici: l'attenzione ne ha
quattro di forma $d_{\text{model}} \times d_{\text{model}}$, mentre la FFN ne
ha due, ciascuna quattro volte più grande, che equivalgono a otto matrici della
stessa dimensione. Otto contro quattro vuol dire due terzi dei parametri alla
FFN e un terzo all'attenzione.

Una linea di ricerca interpreta la FFN come la memoria del modello
{cite}`geva2021transformer`, e questa interpretazione è sostenuta da
esperimenti. Per il bilancio dei parametri, comunque, basta sapere che la FFN è
il blocco più pesante.

```{figure} ../figures/mixture-of-experts.svg
:name: fig-moe-layer
:alt: "Schema di uno strato Mixture of Experts: un token entra in un router, che fra otto esperti disponibili ne seleziona due; solo i due esperti scelti elaborano il token, e le loro uscite vengono combinate in un'unica uscita. I sei esperti non selezionati restano inattivi."
:width: 88%

Uno strato (in inglese *layer*) con otto esperti, di cui due al lavoro: per
ogni token si scelgono i due con il punteggio più alto (*top-2*), e gli altri
sei restano inattivi. Il modello contiene i parametri di tutti e otto, ma ogni
token ne attraversa soltanto due: da qui la separazione fra la dimensione di un
modello e il calcolo necessario a eseguirlo.
```

L'idea consiste nel sostituire la rete feed-forward di uno strato (di ogni
strato, o di uno ogni due) con $N$ copie indipendenti, gli *esperti*, e nel
farle precedere da un piccolo **router**, che per ogni token ne sceglie $k$. Gli
esperti scelti sono uno in Switch Transformer {cite}`fedus2022switch`, due in
Mixtral {cite}`jiang2024mixtral`, otto su 256 in DeepSeek-V3
{cite}`liu2024deepseekv3`. L'attenzione non cambia. [Il modello possiede i
parametri di tutti gli esperti, ma ogni token ne attraversa soltanto
$k$]{.pt-matita}.

Nel Transformer di partenza capacità e calcolo crescono insieme, e un modello
più capace richiede necessariamente più calcolo per ogni token. Lo strato della
{numref}`fig-moe-layer` separa le due grandezze, ma introduce in cambio un
router, che può sbagliare, e richiede memoria anche per gli esperti che quasi
sempre restano inattivi.

`````{tab} Elementare

In una redazione «densa» c'è un solo redattore, bravissimo in tutto, che
rilegge e corregge ogni articolo che arriva (nel modello, ogni token):
cronaca, sport, economia, cucina. La redazione funziona, ma per fare bene
questo lavoro il redattore deve sapere tutto, e più cose deve sapere, più tempo
gli serve per ogni articolo.

La redazione a esperti assume otto redattori, ciascuno con la sua specialità, e
mette all'ingresso uno smistatore (è lui il router), che legge le prime righe
di ogni articolo e lo passa al redattore più adatto, oppure ai due più adatti,
se si vuole una seconda opinione. Un articolo sul mercato dei calciatori va al
redattore sportivo; uno sul restauro di un affresco va all'esperto d'arte.
Questi esempi servono soltanto a fissare le idee: nessuno assegna le
specialità, i redattori le acquisiscono lavorando, e di rado coincidono con le
pagine del giornale. Nel suo insieme la redazione sa molte più cose di prima,
perché ha otto teste invece di una, mentre il lavoro su *un* articolo resta
quello di sempre, finché a occuparsene è un redattore solo. Lo smistatore, nel
bilancio, non pesa: è una persona sola con un elenco di nomi.

Una parte del lavoro, però, non si moltiplica. Ogni articolo passa comunque per
la riunione del mattino, in cui tutti mettono in comune quello che sanno, e la
sala riunioni è una sola: sono aumentati i tavoli di rilettura, non le sale.
Per vedere che cosa comporta, assegniamo un valore alla sala e ai tavoli: se la
sala riunioni vale uno, un tavolo di rilettura vale due. La redazione di prima
valeva tre, cioè un tavolo più la sala. Quella nuova ha otto tavoli, che
valgono sedici, più la sala: in tutto diciassette. Vale cioè quasi sei volte la
redazione di prima, e non otto volte, come sembrerebbe contando soltanto i
tavoli.

Quanto vale il lavoro su un singolo articolo? Se lo rilegge un
redattore solo, vale un tavolo più la sala, cioè tre, come prima, ma con otto
specialisti in redazione al posto di un tuttologo. Se lo rileggono in due, si
arriva a cinque, una volta e mezza abbondante il valore di prima. Per tornare a
tre si assumono redattori a mezzo servizio, in modo che due di loro valgano
quanto il tuttologo.

Le redazioni più recenti spingono più in là l'idea del mezzo servizio: assumono
redattori a un quarto di servizio, quattro volte più numerosi, e su ogni
articolo ne fanno lavorare otto insieme invece di due, così che le squadre
possibili si moltiplicano. Accanto a loro c'è un redattore fisso, che legge
ogni articolo e si occupa di ciò che serve a tutti, in modo che gli specialisti
non debbano impararlo.

In questo consiste la miscela di esperti: separare quanto la redazione sa da
quanta fatica richiede ogni articolo. Otto teste, però, non fanno un giornale
otto volte migliore: il giornale migliora, ma ogni redattore in più aggiunge un
po’ meno del precedente. Il costo si vede negli stipendi: la redazione costa
diciassette, perché vengono pagati tutti e otto i redattori, anche chi oggi non
ha riletto una riga, mentre un articolo, quando lo rilegge un redattore solo,
ne costa tre.

`````

`````{tab} Superiore

Calcoliamo i parametri di un modello di dimensione realistica, con
$d_{\text{model}} = 4096$, dimensione interna della rete feed-forward
$d_{\text{ff}} = 4\,d_{\text{model}} = 16384$ e $n_{\text{strati}} = 32$. Per
ogni strato si ha

$$
\underbrace{2\,d_{\text{model}}\,d_{\text{ff}}}_{\text{FFN}} = 134{,}2 \text{ M},
\qquad
\underbrace{4\,d_{\text{model}}^2}_{\mathbf{W}^Q, \mathbf{W}^K, \mathbf{W}^V,
\mathbf{W}^O} = 67{,}1 \text{ M},
$$

dove il primo termine corrisponde alle due matrici della rete feed-forward e il
secondo alle quattro proiezioni dell'attenzione. Ogni strato ha in tutto
$201{,}3$ M parametri, e i 32 strati ne hanno $6{,}44$ miliardi (embedding
esclusi): nel gergo corrente, un modello «da 7 miliardi». Con una variante
*gated* della FFN, come SwiGLU, le matrici diventano tre invece di due, e il
bilancio dipende dal parametro che si tiene fisso:
se $d_{\text{ff}}$ resta invariato, il primo termine aumenta della metà; se
$d_{\text{ff}}$ si riduce a $\tfrac{8}{3}d_{\text{model}}$, come nella
pratica corrente, il primo termine resta identico. Il bilancio che segue usa
la FFN classica, a due matrici.

Sostituiamo ora ogni FFN con $N = 8$ esperti della stessa dimensione. I
parametri totali diventano

$$
n_{\text{strati}}\,\bigl(N \cdot 2\,d_{\text{model}}\,d_{\text{ff}} + 4\,d_{\text{model}}^2\bigr)
= 32 \times (8 \times 134{,}2 + 67{,}1)\text{ M} = 36{,}5 \text{ miliardi},
$$

mentre i parametri attivi, cioè quelli che un singolo token attraversa, con
$k = 1$ valgono

$$
n_{\text{strati}}\,\bigl(k \cdot 2\,d_{\text{model}}\,d_{\text{ff}} + 4\,d_{\text{model}}^2\bigr)
= 32 \times (134{,}2 + 67{,}1)\text{ M} = 6{,}44 \text{ miliardi},
$$

cioè quanto il modello denso di partenza. In definitiva, a parità di
calcolo per token, il modello ha quasi sei volte i parametri
($36{,}5 / 6{,}44 \approx 5{,}7$). Se la FFN fosse SwiGLU, a $d_{\text{ff}}$
invariato il rapporto salirebbe a
$(8 \times 201{,}3 + 67{,}1)/(201{,}3 + 67{,}1) = 6{,}25$, mentre con
$d_{\text{ff}}$ ridotto a $\tfrac{8}{3}d_{\text{model}}$ resterebbe $5{,}7$.

Con $k = 2$ ed esperti della stessa dimensione, i parametri attivi salgono a
$10{,}7$ miliardi, cioè $1{,}7$ volte quelli del modello denso. Per tornare al
calcolo del denso si riduce la $d_{\text{ff}}$ di ciascun esperto, in modo che
due esperti dimezzati costino quanto una FFN intera. Mixtral 8x7B
{cite}`jiang2024mixtral` ha scelto l'altra strada: $k = 2$ su $N = 8$ esperti
SwiGLU di dimensione piena ($d_{\text{ff}} = 14\,336$), su 32 strati con
$d_{\text{model}} = 4096$. La stessa formula, con tre matrici per esperto
invece di due, dà circa 47,2 miliardi di parametri totali e 13,4 attivi.

Le cifre dichiarate nell'annuncio di Mistral, 46,7 e 12,9 (l'articolo le
arrotonda a 47 e 13), sono più basse di circa mezzo miliardo, per effetto di
due fattori di segno opposto. Il primo è che Mixtral usa la
{doc}`GQA <attenzione-in-pratica>` (otto teste di chiave e valore per
trentadue di query, cioè 42 M di parametri per strato invece di 67), e sui 32
strati questo toglie $0{,}8$ miliardi. Il secondo è che gli embedding e la
testa di uscita, che la formula non conta, ne aggiungono $0{,}26$. Il nome
suggerirebbe $8 \times 7 = 56$ miliardi, ma l'attenzione e gli embedding non
si moltiplicano: si moltiplicano solo le FFN.

Gli esperti **a grana fine** (*fine-grained*) portano fino in fondo l'idea di
ridurre la $d_{\text{ff}}$. DeepSeekMoE {cite}`dai2024deepseekmoe` divide ogni
esperto in $m$ sotto-esperti con dimensione interna $d_{\text{ff}}/m$ e ne
attiva $mk$ su $mN$. I parametri totali e attivi non cambiano, ma le
combinazioni di esperti possibili passano da $\binom{N}{k}$ a $\binom{mN}{mk}$:
con $N = 16$, $k = 2$ e $m = 4$, da $120$ a circa $4{,}4 \times 10^9$.
DeepSeekMoE isola poi $K_s$ esperti **condivisi** (*shared experts*), che ogni
token attraversa sempre e che, nelle intenzioni degli autori, raccolgono il
sapere comune, in modo che gli esperti instradati non debbano ripeterlo.
L'uscita dello strato diventa

$$
\mathbf{y} = \sum_{s=1}^{K_s} E_s(\mathbf{x})
+ \sum_{i \,\in\, \text{top-}(mk - K_s)} g_i(\mathbf{x})\, E_i(\mathbf{x}),
$$

dove $g_i(\mathbf{x})$ è la softmax dei punteggi degli esperti instradati,
calcolata su tutti e non rinormalizzata sui soli scelti. DeepSeek-V3
{cite}`liu2024deepseekv3` ha un esperto condiviso e 256 esperti instradati, di
cui 8 attivi per token, ciascuno con $d_{\text{ff}} = 2048$; i suoi primi tre
strati restano densi.

Il router contiene pochi parametri: una matrice
$\mathbf{W}_g \in \mathbb{R}^{N \times d_{\text{model}}}$ per strato, cioè
$8 \times 4096 = 32\,768$ parametri, poco più di un milione sull'intero
modello, pari allo $0{,}003\%$ del totale.

Quale vantaggio danno, allora, i parametri aggiuntivi? Nelle prove di Switch
Transformer, a parità di operazioni per token, il modello con 64 esperti
raggiunge la qualità di T5-Base in un settimo del tempo di addestramento
{cite}`fedus2022switch`. Il guadagno, però, non è proporzionale ai parametri
totali: la loss di un modello a esperti migliora come una legge di potenza nel
numero di esperti, e il miglioramento si riduce al crescere della dimensione
del modello di base {cite}`clark2022unified`. Il limite superiore della qualità
resta quello del modello denso con gli stessi parametri totali, che però
richiede molto più calcolo per ogni token {cite}`dai2024deepseekmoe`.

`````

Un modello costruito in questo modo si dice **sparso** (*sparse*), perché per
ogni token attiva solo una parte di sé; il modello di partenza, che attivava
tutto, si dice **denso** (*dense*). Un modello sparso si descrive con due
numeri, che vanno citati insieme: i **parametri totali** indicano quanta
memoria serve per contenerlo, i **parametri attivi** quanto calcolo richiede
ogni token. Mixtral 8x7B ha circa 47 miliardi di parametri totali e 13 attivi
{cite}`jiang2024mixtral`; un modello denso da 6,44 miliardi di parametri, in
cui la FFN di ogni strato fosse sostituita da otto esperti, di cui uno attivo
per token, ne avrebbe 36,5 totali e 6,44 attivi. Citato da solo, uno dei due
numeri fa credere a un modello molto più grande, o molto più piccolo, di quanto
sia in realtà.

## Come sceglie il router

Il router è uno strato lineare. Dal vettore $\mathbf{x}$ che rappresenta il
token ricava $N$ punteggi, uno per esperto, e ciascun punteggio è il prodotto
scalare fra $\mathbf{x}$ e una riga della matrice del router: è la stessa
operazione con cui l'attenzione confronta una query con una chiave. Dei
punteggi si tengono poi i $k$ più alti, che vengono trasformati in pesi con
somma uno (i pesi della miscela, da non confondere con i parametri del
modello). L'uscita dello strato è la somma delle risposte degli esperti
scelti, ciascuna moltiplicata per il suo peso.

`````{tab} Elementare

Vediamo un esempio con quattro esperti e numeri concreti. Arriva un token, e
il router gli assegna quattro punteggi, uno per esperto:

| esperto | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| punteggio | $2{,}0$ | $0{,}5$ | $1{,}5$ | $-1{,}0$ |

Con $k = 2$ si tengono i due esperti con il punteggio più alto, l'esperto 1 e
l'esperto 3, e si scartano gli altri due, che per questo token semplicemente
non esistono. Restano da decidere le proporzioni della miscela, cioè da
trasformare i due punteggi ($2{,}0$ e $1{,}5$) in due percentuali che sommino a
cento. Il procedimento usato di solito si chiama softmax, ed è una divisione
con un passaggio in più. Si prende il numero $e = 2{,}718\ldots$ e lo si eleva
a ciascun punteggio, poi si divide ciascun risultato per la somma di tutti.
Anche quando l'esponente ha la virgola, l'operazione resta una potenza come
quelle che si conoscono con gli esponenti interi, e il calcolo lo esegue una
calcolatrice: più il punteggio è alto, più il risultato cresce.

Con i nostri due punteggi si ha $e^{2{,}0} = 7{,}39$ e $e^{1{,}5} = 4{,}48$,
che sommati fanno $11{,}87$; quindi $7{,}39 / 11{,}87 = 0{,}62$ e
$4{,}48 / 11{,}87 = 0{,}38$. Si ottengono così due pesi che sommano a uno, e il
primo è un po’ più grande perché il suo punteggio era più alto. L'elevamento a
potenza serve a due cose: impedisce che escano numeri negativi, e allarga le
differenze, in modo che anche mezzo punto di vantaggio conti.

L'uscita è la media pesata delle due risposte: il 62% della risposta
dell'esperto 1 più il 38% di quella dell'esperto 3. Il token ha attraversato
due reti su quattro, e le altre due sono rimaste ferme, senza eseguire calcoli e
senza costare nulla.

La softmax si applica *dopo* aver tenuto i due migliori, non prima. Applicata a
tutti e quattro i punteggi (con lo stesso procedimento, ma dividendo per la
somma di quattro numeri invece che di due) darebbe $0{,}53$, $0{,}12$,
$0{,}32$ e $0{,}03$, e i due esperti scelti insieme arriverebbero solo a
$0{,}85$. Scartando il resto, l'uscita resterebbe sistematicamente più piccola
del dovuto. Se invece le proporzioni si ricalcolano sui soli esperti scelti,
la loro somma fa sempre cento per cento.

Con un esperto solo, però, questa regola va abbandonata: se le proporzioni
fossero ricalcolate su di lui soltanto, il suo peso varrebbe sempre il cento
per cento, qualunque punteggio avesse ricevuto, e il punteggio non conterebbe
più niente. Chi sceglie un esperto solo gli lascia allora la proporzione
calcolata su tutti e quattro, cioè lo $0{,}53$ di prima.

Scegliere gli esperti costa quasi niente, anche se il router assegna un
punteggio a tutti, compresi quelli che poi scarta. Un punteggio è il confronto
fra due liste di numeri, e ne servono quattro, uno per esperto, mentre la rete
di un esperto, in un modello reale, esegue milioni di operazioni.

Esiste poi una variante che, prima di tenere i migliori, aggiunge a ogni
punteggio un piccolo numero estratto a caso. In questo modo un esperto escluso
per poco viene scelto ogni tanto. Soprattutto, il numero di token che tocca a
ciascun esperto smette di cambiare a scatti e diventa una probabilità, che si
può correggere di poco alla volta: è questa probabilità che serve a tenere il
lavoro bilanciato.

`````

`````{tab} Superiore

Siano $\mathbf{x} \in \mathbb{R}^{d_{\text{model}}}$ la rappresentazione di un
token in ingresso allo strato,
$\mathbf{W}_g \in \mathbb{R}^{N \times d_{\text{model}}}$ la matrice del router
ed $E_1, \dots, E_N$ gli esperti, ciascuno dei quali è una FFN indipendente. I
pesi della miscela sono

$$
G(\mathbf{x}) =
\operatorname{softmax}\bigl(\text{top-}k(\mathbf{W}_g\,\mathbf{x})\bigr),
$$

dove $\text{top-}k(\cdot)$ conserva le $k$ componenti maggiori e pone le altre
a $-\infty$. In questo modo la softmax assegna alle componenti scartate un peso
esattamente nullo e normalizza sulle sole componenti selezionate; è la
formulazione di Shazeer e colleghi {cite}`shazeer2017outrageously`. L'uscita
dello strato è

$$
\mathbf{y} = \sum_{i \,\in\, \text{top-}k} G(\mathbf{x})_i \, E_i(\mathbf{x}),
$$

dove $G(\mathbf{x})_i$ è il peso assegnato all'esperto $i$ (i pesi degli
esperti selezionati hanno somma 1) ed $E_i(\mathbf{x})$ è la sua risposta. Ad
esempio, con i punteggi
$\mathbf{W}_g \mathbf{x} = (2{,}0;\ 0{,}5;\ 1{,}5;\ -1{,}0)$ e $k = 2$ vengono
selezionati gli indici 1 e 3, e si ha

$$
G(\mathbf{x})_1 = \frac{e^{2{,}0}}{e^{2{,}0} + e^{1{,}5}} = 0{,}622,
\qquad
G(\mathbf{x})_3 = \frac{e^{1{,}5}}{e^{2{,}0} + e^{1{,}5}} = 0{,}378 .
$$

La rinormalizzazione sui soli $k$ esperti scelti ha però un limite. Con $k = 1$
il peso vale sempre $1$, qualunque sia il punteggio, e il router non riceve
gradiente dalla loss principale, che può raggiungerlo soltanto attraverso i
pesi. Per questo Switch Transformer {cite}`fedus2022switch`, che sceglie un
esperto solo, calcola la softmax su tutti gli $N$ punteggi, prima della
selezione, e non rinormalizza:

$$
p_i(\mathbf{x}) = \operatorname{softmax}(\mathbf{W}_g\,\mathbf{x})_i,
\qquad
\mathbf{y} = p_{i^\ast}(\mathbf{x})\,E_{i^\ast}(\mathbf{x}),
\qquad
i^\ast = \arg\max_i\, p_i(\mathbf{x}).
$$

In questo caso il peso è strettamente minore di $1$ e dipende dal punteggio,
per cui il gradiente può propagarsi all'indietro fino al router; attraverso la
normalizzazione, poi, ricevono un gradiente non nullo anche i punteggi degli
esperti esclusi. Si noti che le due scritture differiscono solo per il
denominatore: $G(\mathbf{x})_i =
p_i(\mathbf{x}) / \sum_{j \in \text{top-}k} p_j(\mathbf{x})$. La softmax dei
$k$ punteggi selezionati coincide cioè con la softmax su tutti i punteggi,
divisa per la probabilità complessiva dei selezionati. Nell'esempio
$p_1 = 0{,}53$ e $p_1 + p_3 = 0{,}85$, da cui si ritrova $0{,}62$.

Il costo del router è $O(N\,d_{\text{model}})$ per token, contro il costo
$O(k\,d_{\text{model}}\,d_{\text{ff}})$ degli esperti: con $N = 8$,
$d_{\text{model}} = 4096$ e $d_{\text{ff}} = 16384$, il router esegue
$32\,768$ moltiplicazioni, contro i $134$ milioni di un solo esperto. Il costo
della selezione è trascurabile.

Nello stesso lavoro Shazeer e colleghi propongono una variante che introduce un
elemento casuale, il **noisy top-k gating**: prima di selezionare i $k$
punteggi maggiori, somma a ciascuno un rumore gaussiano di ampiezza appresa,
$H(\mathbf{x})_i =
(\mathbf{W}_g\mathbf{x})_i + \varepsilon_i\,
\operatorname{softplus}\bigl((\mathbf{W}_{\text{noise}}\mathbf{x})_i\bigr)$ con
$\varepsilon_i \sim \mathcal{N}(0, 1)$. Il rumore rende differenziabile
la stima del carico {cite}`shazeer2017outrageously`. Il numero di token
assegnati a un esperto è infatti un conteggio, e non è differenziabile; la
probabilità che l'esperto entri fra i $k$ selezionati in presenza del rumore,
invece, è una funzione liscia dei punteggi, e su di essa si costruisce una loss
di bilanciamento. Il rumore dà anche a un esperto sfavorito la possibilità di
essere scelto ogni tanto.

`````

La scelta dei $k$ esperti è discreta: un esperto è selezionato oppure escluso,
senza vie di mezzo. Una scelta di questo tipo non lascia passare il gradiente:
se un punteggio si sposta di poco, quasi sempre gli esperti selezionati restano
gli stessi, e quindi la derivata della loss rispetto alla scelta è nulla. Come
può allora il router imparare a smistare i token?

Il router impara attraverso i pesi della miscela, che sono continui e dipendono
dai punteggi. Se un esperto scelto ha dato una risposta utile, l'aggiornamento
alza il punteggio che il router gli assegna, e quindi il suo peso: la volta
successiva il router lo sceglierà più facilmente per un token simile. [Il
router viene corretto in base al risultato degli esperti che ha scelto, mai
direttamente in base alla scelta]{.pt-matita}.

I parametri degli esperti *non* scelti non ricevono gradiente per quel
token: non vengono corretti e non hanno modo di dimostrare che avrebbero fatto
meglio. I loro punteggi nel router possono ricevere un gradiente, se la softmax
è calcolata su tutti gli $N$ esperti, ma l'esperto in sé non viene modificato.
Questa asimmetria fa risparmiare calcolo, ed è all'origine del difetto tipico
dei modelli a esperti.

## Il collasso del router

Senza contromisure, [il router tende a convergere su pochi esperti, sempre gli
stessi]{.pt-matita}. Gli esperti favoriti si addestrano più in fretta e per
questo vengono scelti ancora più spesso, in un circolo che si rinforza da solo
{cite}`shazeer2017outrageously`, mentre gli altri restano parametri
inutilizzati.

`````{tab} Elementare

Torniamo in redazione. All'inizio gli otto redattori sono più o meno ugualmente
bravi, e lo smistatore assegna gli articoli un po’ a caso. Per puro effetto
della sorte, il redattore numero 7 ne riceve qualcuno in più. Lavorando di più
migliora, e lo smistatore impara che gli articoli mandati a lui riescono bene,
per cui gliene manda ancora. Dopo un mese il numero 7 e altri due colleghi
lavorano diciotto ore al giorno, mentre cinque redattori non hanno mai toccato
un articolo. Senza pratica non hanno imparato niente, e non diventeranno mai
abbastanza bravi da meritarne uno. Il circolo si rinforza da solo: il giornale
paga otto stipendi per far lavorare tre redattori, e la ragione per cui ne
aveva assunti otto è svanita.

Il rimedio è amministrativo. A fine mese il direttore guarda un numero solo,
quanto ha sbagliato il giornale, e il suo compito è farlo scendere. A questo
numero si aggiunge ora una seconda voce, che cresce quando il lavoro è
sbilanciato. La seconda voce pesa un centesimo della prima (è il valore scelto
da chi l'ha proposta): abbastanza poco perché, quando specializzarsi rende
molto, al giornale convenga accettare un po’ di squilibrio, e abbastanza da
non poter essere ignorata.

Il direttore calcola la seconda voce in questo modo. Per ogni redattore annota
due numeri: la quota degli articoli che gli sono arrivati, e la quota di
gradimento che in media gli ha dato lo smistatore, contando anche gli articoli
finiti poi a un altro. Moltiplica i due numeri, redattore per redattore, e
somma i prodotti.

Prendiamo quattro redattori e otto articoli: al primo ne arrivano cinque, al
secondo due, al terzo uno e al quarto nessuno, cioè le quote $5/8$, $2/8$,
$1/8$ e $0$; i gradimenti medi sono $0{,}56$, $0{,}24$, $0{,}16$ e $0{,}04$. I
prodotti danno $0{,}35 + 0{,}06 + 0{,}02 + 0 = 0{,}43$, e questa somma,
moltiplicata per quattro (il numero dei redattori), dà $1{,}72$. Se invece
ognuno avesse ricevuto due articoli con un gradimento di un quarto, ogni
prodotto varrebbe un sedicesimo, la somma un quarto, e moltiplicata per
quattro farebbe uno. La moltiplicazione finale serve proprio a far valere uno
il mese in cui il lavoro è ripartito in modo equo, in una redazione di
qualunque grandezza.

Più il lavoro si concentra, più la voce sale sopra uno. La sua spinta verso
l'equilibrio, però, non è una garanzia: se la maggior parte degli articoli va
a un redattore preferito per poco, mentre il gradimento medio pende verso un
altro, il valore può scendere sotto uno anche con il lavoro sbilanciato.

La correzione, poi, si può fare su uno solo dei due numeri. Gli articoli
consegnati sono un numero intero, cinque o sei, e non si possono ritoccare di
pochissimo, mentre il gradimento sì. Si riduce allora il gradimento di ciascun
redattore in proporzione agli articoli che ha ricevuto: al primo, che ne ha
ricevuti cinque, lo si riduce di più, al quarto, che non ne ha ricevuto
nessuno, non lo si riduce affatto. Il gradimento del quarto, anzi, risale per
differenza, perché i gradimenti sono quote e devono sempre sommare a cento.

`````

`````{tab} Superiore

La contromisura standard è una **loss ausiliaria di bilanciamento**
(*auxiliary load balancing loss*), che si somma alla cross-entropia con un
coefficiente piccolo. Nella forma di Switch Transformer
{cite}`fedus2022switch`, per un batch $\mathcal{B}$ di $T$ token e $N$
esperti, essa vale

$$
\mathcal{L}_{\text{aux}} = \alpha\,N \sum_{i=1}^{N} f_i \, P_i,
\qquad
f_i = \frac{1}{T}\sum_{\mathbf{x} \in \mathcal{B}}
\mathbb{1}\{\arg\max_j p_j(\mathbf{x}) = i\},
\qquad
P_i = \frac{1}{T}\sum_{\mathbf{x} \in \mathcal{B}} p_i(\mathbf{x}),
$$

dove $p(\mathbf{x})$ è la distribuzione softmax del router sul token
$\mathbf{x}$, calcolata su tutti gli $N$ punteggi prima della selezione. È un
vettore di $N$ componenti, di cui $p_i(\mathbf{x})$ è quella dell'esperto $i$,
e non coincide con $G(\mathbf{x})$, che vale zero fuori dai $k$ esperti
scelti. Nella formula, poi, $f_i$ è la frazione di token effettivamente
instradati all'esperto $i$ (un conteggio), $P_i$ è la probabilità media che il
router gli ha assegnato (una quantità continua) e $\alpha$ è il peso della
penalità, pari a $10^{-2}$ nell'articolo.

La definizione di $f_i$ con l’$\arg\max$ è quella di Switch, che sceglie un
esperto solo. Con $k > 1$ si conta l'appartenenza ai $k$ esperti scelti,
$f_i =
\frac{1}{kT}\sum_{\mathbf{x}\in\mathcal{B}}
\mathbb{1}\{i\in\text{top-}k(\mathbf{x})\}$, così che $\sum_i f_i = 1$ e il
termine valga ancora $1$ a carico uniforme. Anche la forma
dei pesi della miscela cambia da un modello all'altro: è la softmax sui soli
esperti scelti in Shazeer e colleghi e in Mixtral, la softmax su tutti senza
rinormalizzazione in Switch e in DeepSeekMoE, una sigmoide normalizzata fra gli
esperti scelti in DeepSeek-V3.

Perché quel prodotto spinge verso il carico uniforme? I due vettori $(f_i)$ e
$(P_i)$ stanno entrambi sul simplesso ($\sum_i f_i = \sum_i P_i = 1$) e
tendono a essere allineati, perché l'instradamento segue l’$\arg\max$ delle
stesse probabilità che compongono le $P_i$: gli esperti con $P_i$ alto sono di
norma quelli con $f_i$ alto. In questo regime si può sostituire $f_i$ con
$P_i$, e il prodotto scalare si comporta come $\sum_i P_i^2$. La sostituzione è
un'ipotesi dichiarata, non una conseguenza, ed è lecita solo dove l’$\arg\max$
è netto. A questa somma si applica poi la disuguaglianza di Cauchy-Schwarz fra
il vettore $(P_i)$ e il vettore di tutti uno, che insieme al vincolo
$\sum_i P_i = 1$ fornisce

$$
1 = \Bigl(\sum_{i=1}^{N} P_i \cdot 1\Bigr)^{\!2}
\;\le\; \Bigl(\sum_{i=1}^{N} P_i^2\Bigr)\Bigl(\sum_{i=1}^{N} 1^2\Bigr)
= N \sum_{i=1}^{N} P_i^2 ,
\qquad\text{cioè}\qquad
\sum_{i=1}^{N} P_i^2 \;\ge\; \frac{1}{N},
$$

con uguaglianza se e solo se $(P_i)$ è proporzionale al vettore di tutti uno,
cioè se e solo se il carico è uniforme. Moltiplicando per $N$ si ottiene un
termine che vale $1$ quando il carico è uniforme e cresce man mano che il
carico si concentra. L'argomento, però, è euristico: quando
i punteggi sono quasi alla pari, l'allineamento fra $(f_i)$ e $(P_i)$ si
allenta, ed esistono configurazioni non uniformi in cui il termine scende sotto
$1$. Del resto, Fedus e colleghi presentano la loss come un *incentivo* al
bilanciamento, non come una garanzia.

Consideriamo ad esempio $N = 4$ esperti e $T = 8$ token, di cui cinque vanno al
primo esperto, due al secondo, uno al terzo e nessuno al quarto. I vettori
$(f_i) = (0{,}625;\ 0{,}25;\ 0{,}125;\ 0)$ e
$(P_i) = (0{,}56;\ 0{,}24;\ 0{,}16;\ 0{,}04)$ danno
$4 \times 0{,}43 = 1{,}72$, contro l’$1{,}00$ del caso uniforme.

Il conteggio $f_i$ non è differenziabile, perché nasce dalla stessa selezione
discreta del router; la derivata passa quindi soltanto attraverso $P_i$:

$$
\frac{\partial \mathcal{L}_{\text{aux}}}{\partial P_i} = \alpha\,N\,f_i ,
$$

cioè una spinta verso il basso proporzionale al carico già ricevuto. Il
gradiente abbassa quindi i punteggi degli esperti più richiesti, mentre gli
esperti privi di token non subiscono spinte negative e risalgono per
differenza. A instradamento fissato la penalità è lineare nelle
$P_i$, e in questo regime è ben condizionata: il gradiente non dipende dal
punto del simplesso in cui ci si trova. La linearità, però, è locale e non
globale. Il vettore $(f_i)$ dipende dagli stessi parametri del router, e quando
l'instradamento varia cambia anche il coefficiente della penalità; per questo
il paesaggio della loss ausiliaria è noto dagli esperimenti, non da una
dimostrazione.

Due lavori successivi modificano questa impostazione. ST-MoE
{cite}`zoph2022stmoe` non sostituisce la loss di bilanciamento, ma le aggiunge
una *router z-loss*, con peso $10^{-3}$,
$\frac{1}{T}\sum_{\mathbf{x}}\big(\log\sum_j
e^{(\mathbf{W}_g\mathbf{x})_j}\big)^2$, che ha un altro scopo, la stabilità:
tiene piccoli i logit del router, e con essi gli errori di arrotondamento delle
esponenziali in precisione ridotta.

DeepSeek-V3 {cite}`liu2024deepseekv3` risponde invece ai difetti della loss
ausiliaria, che con un peso alto peggiora anche la qualità del modello. Ne
conserva solo una versione calcolata per sequenza, con un peso minimo
($10^{-4}$), contro gli squilibri estremi all'interno di uno stesso testo, e
affida il resto del bilanciamento a un bias $b_i$ sommato a ogni punteggio. Il
bias serve solo a scegliere i $k$ esperti, non a pesarli, e a ogni passo viene
abbassato di poco per gli esperti sovraccarichi e alzato per quelli
sottoutilizzati. Così il bilanciamento, per la maggior parte, non passa più
dalla loss ma da una regola di controllo, e quasi non interferisce con il
gradiente della cross-entropia.

`````

### La capacità, e i token che cadono

Il bilanciamento è solo una spinta statistica, per cui in un batch qualsiasi un
esperto può comunque ricevere più token di quanti ne possa elaborare. Molte
implementazioni fissano allora in anticipo una **capacità** (*expert
capacity*), cioè il numero massimo di token che ciascun esperto accetta per
batch. La capacità è il carico medio, moltiplicato per un margine di sicurezza
e arrotondato per eccesso:

$$
\text{capacità} = \left\lceil c\,\frac{k\,T}{N} \right\rceil,
$$

dove $T$ è il numero di token del batch, $N$ il numero di esperti e $k$ il
numero di esperti che sceglie ogni token, per cui $kT/N$ è il carico di ciascun
esperto quando la ripartizione è perfettamente uniforme. Il coefficiente $c$ è
il *capacity factor*, cioè il margine, di solito pari a 1 o poco più: Switch
Transformer {cite}`fedus2022switch`, che ha $k = 1$, rende meglio con valori
fra $1{,}0$ e $1{,}25$, mentre GShard {cite}`lepikhin2021gshard`, con $k = 2$,
dà a ogni esperto $2T/N$ posti per ogni gruppo di $T$ token. I simboli
$\lceil\cdot\rceil$ indicano l'arrotondamento all'intero superiore.

Consideriamo un esempio con $k = 1$. Con $T = 8$ token e $N = 4$ esperti, in
condizioni ideali ogni esperto riceverebbe due token; il margine $c = 1{,}25$
porta la capacità a $2 \times 1{,}25 = 2{,}5$, che arrotondato per eccesso dà
$3$. Un esperto a cui fossero assegnati cinque token ne elabora dunque tre e ne
lascia cadere due. Con $k = 2$ il carico medio raddoppia, e con esso la
capacità: dimenticare il fattore $k$ vorrebbe dire, con $c = 1$, far cadere
metà delle assegnazioni anche quando il carico è perfettamente uniforme.

Che cosa succede ai token che cadono? Non succede nulla di drammatico. Lo
strato non produce alcuna uscita per quel token, ma resta la
connessione residua descritta nella
{doc}`sezione sull'attenzione <attenzione>` (la «scorciatoia»): poiché l'uscita
del blocco si somma all'ingresso, il token attraversa lo strato immutato, come
se lo strato non ci fosse. Non compare nessun errore e nessun messaggio: si
perde soltanto un po’ di qualità, in silenzio. Alzare $c$
riduce i token che cadono, ma richiede buffer più grandi, cioè spreca memoria
per posti che restano vuoti.

Il tetto di capacità ha anche una conseguenza più insidiosa: [il destino di un
token dipende dagli altri token del batch]{.pt-matita}. Lo stesso identico
input, in un batch diverso, può ricevere un trattamento diverso, e il modello
smette di essere una funzione del solo esempio. Chi cerca la causa di un
comportamento anomalo deve tenerne conto.

Il tetto, però, non è obbligatorio. MegaBlocks {cite}`gale2023megablocks` non
scarta mai un token e lascia che ogni esperto ne riceva un numero variabile (è
la soluzione adottata nell'articolo di Mixtral), mentre DeepSeek-V3 dichiara di
non scartare token né in addestramento né in inferenza
{cite}`liu2024deepseekv3`. In questo caso il costo si sposta sui kernel, che
devono moltiplicare matrici di dimensione diversa per ogni esperto, e sul
bilanciamento, che deve mantenere corte le code.

## Il conto si sposta, non sparisce

[Il risparmio riguarda il calcolo, non la memoria]{.pt-matita}. Gli esperti
che nessun token attraversa non eseguono operazioni, ma i loro pesi devono
restare caricati in memoria, perché il token successivo potrebbe sceglierli.

`````{tab} Elementare

Otto stipendi vogliono dire anche otto scrivanie. I redattori fermi occupano il
loro posto anche quando non lavorano, e la sala riunioni resta a disposizione
di tutti: l'ufficio deve essere quasi sei volte più grande di prima. Se un
ufficio così grande non si trova, i redattori vanno distribuiti in sedi
diverse, sparse per la città. A quel punto lavorare su un articolo costa poco,
ma *consegnarlo* costa molto: ogni articolo attraversa la città per arrivare
al suo specialista, e la riattraversa per andare in stampa.

Le sedi sparse per la città esistono davvero. Un modello di questa dimensione,
durante l'addestramento, non sta su una sola scheda grafica (il processore
specializzato nell'eseguire molti calcoli insieme): lo si divide fra molte
schede, e gli esperti finiscono su schede diverse. Il lavoro risparmiato si
ripresenta allora sotto forma di traffico: per ogni strato del modello, due
traversate della città, una all'andata e una al ritorno. Questo viavai conviene
solo se ogni specialista, ricevuto l'articolo, ci lavora molto più a lungo del
tempo che un furgone impiega a portarglielo; per questo le sedi più lontane si
usano il meno possibile.

I furgoni, inoltre, non si possono caricare la sera prima. Lo smistatore decide
la mattina stessa, un articolo alla volta, dove mandare ciascuno, e quanti
articoli tocchino a ogni sede si sa soltanto allora. Si può prenotare un
furgone di misura fissa, ma allora parte spesso mezzo vuoto; e finché i furgoni
sono per strada, le sedi restano ferme. Se il lavoro è sbilanciato, la sede più
affollata fa aspettare tutte le altre, che hanno finito da tempo. Tenere il
carico in equilibrio serve a far uscire un buon giornale, ma anche a non pagare
venti sedi per farne lavorare tre.

Quando poi il giornale scrive, cioè quando il modello genera il testo una
parola alla volta, il tempo si perde in un punto a cui nessuno fa caso. In
ogni sede ci sono migliaia di penne, velocissime perché fatte apposta per i
calcoli. Il materiale con cui si scrive, però, cioè
ciò che il modello ha imparato, sta nei faldoni giù in archivio, e
dall'archivio al piano di lavoro c'è un solo montacarichi. Le penne aspettano i
faldoni, e la giornata passa tutta in questa attesa. In questa fase
risparmiare sulle penne serve a poco: conta quanti faldoni il montacarichi deve
portare su.

Se il giornale a esperti risparmi anche sui viaggi del montacarichi dipende da
quanti articoli sono in lavorazione contemporaneamente. Con un articolo alla
volta, i due faldoni degli specialisti scelti sono gli unici da portare su: il
montacarichi fa pochi viaggi, e il vantaggio si avverte per intero. Con
centinaia di articoli insieme, ciascuno chiama i propri specialisti, e sul
montacarichi finiscono per salire quasi tutti i faldoni: la fatica torna quella
dell'archivio intero, e le penne restano quasi ferme.

Il vantaggio ritorna con migliaia di articoli in lavorazione. A quel punto ogni
faldone portato al piano serve a così tanti articoli che il viaggio si ripaga:
l'attesa si sposta di nuovo sulle penne, ed è proprio sulle penne che il
giornale a esperti risparmia. Nella fascia intermedia, con qualche centinaio di
articoli, si perdono entrambi i vantaggi: i faldoni salgono quasi tutti, ma gli
articoli non sono ancora abbastanza da ripagare i viaggi.

`````

`````{tab} Superiore

La memoria occupata si ricava subito. Il modello sparso da $36{,}5$ miliardi di
parametri, in precisione a 16 bit, occupa $36{,}5 \times 2 \approx 73$ GB per
i soli pesi, contro i $12{,}9$ GB del modello denso che richiede lo stesso
calcolo per token. Il compromesso è esplicito: quasi sei volte la memoria a
parità di calcolo.

In addestramento distribuito la strategia naturale è l’expert parallelism, già
nominato nella {doc}`sezione sul parallelismo distribuito
</GPU/parallelismo-distribuito>` accanto agli assi dati, tensor e pipeline:
gli esperti di ciascuno strato vengono distribuiti fra le schede, pochi per
GPU. Lo schema di comunicazione che ne deriva non è l'all-reduce del
parallelismo dati, ma un **all-to-all**: ogni GPU invia a ogni altra i token
destinati agli esperti che quella ospita, e ne riceve indietro le uscite. Per
ogni strato MoE servono due all-to-all, uno all'andata e uno al ritorno: ogni
token invia il suo vettore a $k$ esperti e ne riceve $k$ uscite, cioè
$2k\,d_{\text{model}}$ elementi per token, per strato e per passata in avanti,
meno la quota che resta sulla stessa scheda.

Il peso di questi scambi dipende dal rapporto fra le operazioni eseguite e i
byte scambiati. Un esperto esegue circa $4\,d_{\text{model}}\,d_{\text{ff}}$
operazioni per token e scambia $2\,d_{\text{model}}$ elementi, cioè
$d_{\text{ff}}$ operazioni per byte in 16 bit, qualunque siano $k$ e
$d_{\text{model}}$. Perché la comunicazione si sovrapponga al calcolo senza
rallentarlo, questo rapporto deve superare quello fra la potenza di calcolo e
la banda della rete, che per le GPU Shazeer e colleghi stimano nell'ordine
delle migliaia {cite}`shazeer2017outrageously`. Fra nodi diversi, dove la banda
è minore, DeepSeek-V3 invia ogni token al più su quattro nodi, per contenere
questo costo {cite}`liu2024deepseekv3`.

Due proprietà rendono l'all-to-all poco agevole. La prima riguarda il volume
dei dati. Con i buffer a capacità fissa il volume è costante ma in parte vuoto,
fatto di posti riservati e mai occupati; senza tetto, invece, dipende dalla
distribuzione del routing, che cambia a ogni batch, e il traffico che ne
risulta è irregolare, difficile da sovrapporre al calcolo come si fa con
l'all-reduce di `DistributedDataParallel`. La seconda proprietà è che
l'all-to-all fa da barriera implicita: la GPU con l'esperto più affollato detta
il ritmo a tutte le altre. Questa, insieme alla qualità del modello, è la
ragione economica della loss di bilanciamento.

In inferenza, come mostra in dettaglio la {doc}`sezione su LLMOps
</MLOps/llmops>`, la generazione è memory-bound: il tempo per token è dominato
dal trasferimento dei pesi dalla memoria della GPU, non dal calcolo. Per
questo l'efficacia della sparsità dipende dalla dimensione del batch. Con poche
sequenze in elaborazione si leggono solo i $k$ esperti selezionati, e la
latenza per token resta quella del modello piccolo. Appena il batch cresce,
però, token diversi scelgono esperti diversi. Con un routing uniforme, la
probabilità che un esperto non venga scelto da nessuno di $T$ token è
$(1 - k/N)^T$, che con $N = 8$ e $k = 2$ scende sotto l’$1\%$ già a $T = 17$,
e con i 256 esperti e $k = 8$ di DeepSeek-V3 a $T = 146$. Di conseguenza si
torna a leggere quasi tutti i pesi, e il modello si comporta, quanto a banda,
come i suoi $73$ GB: la sparsità del calcolo non si traduce automaticamente in
sparsità del traffico di memoria.

Il vantaggio ritorna quando il batch è così grande che ogni esperto satura il
calcolo. Un esperto che riceve $m$ token esegue circa $2m$ operazioni per ogni
parametro letto, cioè $m$ operazioni per byte in 16 bit, e supera il ginocchio
del {doc}`roofline </GPU/gerarchia-memoria>` (circa 300 operazioni per byte su
una H100) quando $m$ arriva a qualche centinaio. Con un routing uniforme
servono allora circa $mN/k$ token in elaborazione contemporanea per strato: un
migliaio per $N/k = 4$, e quasi diecimila per i 256 esperti e $k = 8$ di
DeepSeek-V3. Per questo un modello a esperti usato in produzione su larga scala
ripartisce gli esperti su molte schede: DeepSeek-V3, ad esempio, ne usa 32 per
leggere i prompt e 320 per generare, in modo che a ogni esperto arrivi un batch
abbastanza grande {cite}`liu2024deepseekv3`.

Nei regimi intermedi, con batch di decine o centinaia di token, si perdono
entrambi i vantaggi: la memoria viene letta per intero, ma il calcolo non basta
a saturare l'hardware.

`````

La miscela di esperti sposta dunque il collo di bottiglia dal calcolo alla
memoria e alla comunicazione. Conviene a chi addestra su molte macchine
collegate da reti veloci, a chi risponde a poche richieste per volta e a chi ne
riceve così tante da tenere occupato ogni esperto. Rende meno a chi
deve far stare il modello in una macchina sola, o a chi elabora insieme un
numero intermedio di richieste, decine o centinaia.

## Da un'idea del 1991

L'idea esisteva già trent'anni prima dell'hardware che l'ha resa utile. Nel
1991 Robert Jacobs, Michael Jordan, Steven Nowlan e Geoffrey Hinton pubblicano
su *Neural Computation* un articolo intitolato *Adaptive Mixtures of Local
Experts* {cite}`jacobs1991adaptive`. La proposta contiene già l'essenziale: più
reti separate, e una **gating network** (letteralmente «rete cancello»,
l'antenato del router) che impara a pesarle a seconda dell'input, in modo che
ciascuna rete si specializzi su un tipo di dati invece di raggiungere un
compromesso mediocre su tutto. Manca però la sparsità. La miscela era densa:
tutti gli esperti elaboravano ogni input, e le loro risposte venivano mediate.
L'architettura serviva a farli imparare meglio, senza alcun risparmio di
calcolo.

Il passo decisivo arriva nel 2017, con *Outrageously Large Neural Networks: The
Sparsely-Gated Mixture-of-Experts Layer* di Noam Shazeer e colleghi
{cite}`shazeer2017outrageously`, lo stesso anno di *Attention Is All You Need*
{cite}`vaswani2017attention` e con un autore in comune. In questo lavoro il
gating diventa sparso: si calcolano solo i $k$ esperti scelti, e la miscela non
serve più a combinare modelli, ma ad aumentare i parametri senza aumentare
il calcolo. Lo strato viene inserito fra strati LSTM (l'articolo esce a
gennaio, e i Transformer arriveranno cinque mesi dopo), e il modello arriva a
contenere fino a 137 miliardi di parametri. È anche il lavoro che mette a fuoco
lo squilibrio di carico e il collasso del router. Il fenomeno era già stato
osservato da Eigen, Ranzato e Sutskever {cite}`eigen2013learning`, che lo
contrastavano con un tetto imposto a mano sulle assegnazioni; Shazeer e
colleghi introducono invece una loss ausiliaria, che lo corregge durante
l'addestramento.

Nel 2020 GShard {cite}`lepikhin2021gshard` porta il meccanismo nel
Transformer, nella forma che si usa ancora: la rete feed-forward di uno strato
ogni due viene sostituita da un banco di esperti, con due esperti per token e
un tetto alla capacità che lascia cadere i token in eccesso. Gli esperti sono
distribuiti su migliaia di acceleratori, che si scambiano token continuamente
(il modello da 600 miliardi di parametri è addestrato su 2048 TPU in quattro
giorni). Poco più di sei mesi dopo, nel gennaio 2021, Switch Transformer
{cite}`fedus2022switch` compie una scelta controintuitiva: un solo esperto per
token (il *top-1*), dove GShard ne teneva due. Gli autori attribuiscono a
Shazeer e colleghi la congettura che ne servissero almeno due perché il router
ricevesse un gradiente. Se il peso viene rinormalizzato sul solo esperto
scelto, infatti, vale sempre uno, qualunque punteggio gli sia stato assegnato,
e un peso costante non trasmette alcun gradiente al router.

Fedus, Zoph e Shazeer non rinormalizzano: il
peso resta la probabilità calcolata su tutti gli $N$ esperti, un numero minore
di uno che dipende dal punteggio, e così il gradiente arriva al router. La
rinormalizzazione serve quando gli esperti scelti sono più d'uno, per non
perdere per strada una parte dell'uscita; con un esperto solo, il peso diventa
un fattore di scala che cambia da token a token. Scegliere un solo esperto,
oltre a questo, dimezza il traffico fra le schede, semplifica il codice e
permette tetti di capacità più bassi.

Switch Transformer introduce anche gli accorgimenti che rendono stabile
l'addestramento, e il principale riguarda la precisione dei numeri. Per
aumentare la velocità il modello adotta un formato a 16 bit, `bfloat16`, ma il
router lavora in `float32`, a 32 bit: il primo formato conserva 8 cifre binarie
significative, il secondo 24. Un lavoro
successivo, ST-MoE {cite}`zoph2022stmoe`, ne spiega la ragione: l'esponenziale
della softmax amplifica gli errori di arrotondamento. Ad esempio, con dieci
punteggi pari a $128$ e uno pari a $128{,}5$, in `bfloat16` il $128{,}5$
diventa $128$, e il peso dell'esperto migliore scende da $0{,}142$ a
$0{,}091$. L'ordine dei punteggi cambia di rado, ma il peso che moltiplica
l'uscita dell'esperto cambia di oltre un terzo.

Dal 2024 l'architettura sparsa è stata scelta da diversi modelli aperti di
grandi dimensioni: Mixtral 8x7B (articolo del gennaio 2024) ha circa 47
miliardi di parametri totali e 13 attivi {cite}`jiang2024mixtral`, mentre
DeepSeek-V3 (dicembre 2024) ne conta 671 totali e 37 attivi
{cite}`liu2024deepseekv3`.

I limiti documentati sono due. Il primo riguarda la rifinitura diretta su un
compito piccolo: i modelli sparsi tendono a sovradattarsi, e per questo Switch
Transformer alza il dropout all'interno degli esperti (0,4 contro lo 0,1 del
resto del modello). Il quadro cambia se i modelli passano prima per
l'instruction tuning descritto nella {doc}`sezione sul post-training
<post-training>`, perché in quel caso ne traggono un guadagno maggiore dei
modelli densi {cite}`shen2023moe`. Il secondo limite riguarda la
specializzazione. Nell'analisi del routing di Mixtral la distribuzione degli
esperti è quasi la stessa per articoli scientifici di arXiv, di biologia e di
filosofia, e a distinguere i token è piuttosto la sintassi (la parola `self`
del codice Python, i rientri) {cite}`jiang2024mixtral`; nel 2017, su un
modello a LSTM, Shazeer e colleghi avevano invece osservato esperti
specializzati per sintassi e per significato. «Esperti» è una
metafora comoda, non una descrizione verificata.

## In pratica: uno strato MoE in PyTorch

La classe `StratoMoE` implementa lo strato completo, e lavora in quattro passi:
il router assegna un punteggio a ogni esperto per ogni token, i punteggi
diventano probabilità, `torch.topk` tiene i $k$ esperti migliori con i loro
pesi, e ogni esperto elabora soltanto i token che lo hanno scelto. Mancano le
ottimizzazioni che servono in pratica (lo smistamento dei token fra le schede,
i buffer di capacità preallocati), e il ciclo `for` sugli esperti sarebbe
inaccettabile su larga scala. Manca anche la loss di bilanciamento, che non
serve alla correttezza dello strato ma al suo addestramento: addestrando
questo strato così com'è si andrebbe incontro, con ogni probabilità, al
collasso del router. Per calcolarla bastano poche righe, a partire da `indici`
e `probabilita`, già disponibili nel metodo `forward`.

```python
import torch
from torch import nn


class StratoMoE(nn.Module):
    """Uno strato Mixture of Experts: N esperti FFN e un router top-k."""

    def __init__(self, d_model=64, d_ff=256, n_esperti=8, k=2):
        super().__init__()
        self.k = k
        self.esperti = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
            )
            for _ in range(n_esperti)
        ])
        self.router = nn.Linear(d_model, n_esperti, bias=False)  # la matrice W_g

    def forward(self, x):                       # x: [batch, seq, d_model]
        forma = x.shape
        x = x.reshape(-1, forma[-1])            # i token diventano una lista piatta
        punteggi = self.router(x)               # [T, N]: un punteggio per esperto
        probabilita = torch.softmax(punteggi, dim=-1)   # p(x), su tutti gli N
        valori, indici = torch.topk(probabilita, self.k, dim=-1)  # i k migliori
        if self.k > 1:
            # rinormalizzati sui k scelti: e' la softmax dei soli k punteggi
            pesi = valori / valori.sum(dim=-1, keepdim=True)
        else:
            # k = 1, come in Switch: il peso resta p_i < 1 e il router impara
            pesi = valori

        y = torch.zeros_like(x)
        for i, esperto in enumerate(self.esperti):
            # quali token hanno scelto l'esperto i, e in quale delle k posizioni
            token, posto = (indici == i).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue                        # esperto inutilizzato in questo batch
            contributo = esperto(x[token])      # solo i suoi token, non tutti
            y[token] = y[token] + pesi[token, posto].unsqueeze(-1) * contributo
        return y.reshape(forma)
```

I pesi sono le probabilità dei $k$ esperti selezionati da `topk`, divise per
la loro somma: è la rinormalizzazione sui soli esperti scelti, e coincide con
la softmax dei soli $k$ punteggi. Con $k = 1$ questa divisione darebbe sempre
$1$, e il router non potrebbe imparare; il codice lascia allora la probabilità
invariata, come fa Switch Transformer. Ogni esperto viene applicato a
`x[token]`, cioè a un sottoinsieme delle righe, ed è qui che si risparmia
calcolo: se nessun token lo ha scelto, l'esperto non viene eseguito affatto.

Controlliamo i calcoli con gli iperparametri di default, e poi il caso $k = 1$:

```python
torch.manual_seed(0)
strato = StratoMoE(d_model=64, d_ff=256, n_esperti=8, k=2)

x = torch.randn(2, 5, 64)          # 2 frasi da 5 token
print(strato(x).shape)             # la forma non cambia

per_esperto = sum(p.numel() for p in strato.esperti[0].parameters())
router = strato.router.weight.numel()
totali = sum(p.numel() for p in strato.parameters())
attivi = per_esperto * strato.k
print(per_esperto, per_esperto * 8, router, totali, attivi)
print(f"{totali / attivi:.3f} {totali / (attivi + router):.2f}")

# con un esperto solo per token il router riceve ancora un gradiente?
uno = StratoMoE(d_model=64, d_ff=256, n_esperti=8, k=1)
uno(x).pow(2).sum().backward()
print(bool(uno.router.weight.grad.norm() > 1e-3))
```

```text
torch.Size([2, 5, 64])
33088 264704 512 265216 66176
4.008 3.98
True
```

Ogni esperto è composto da due matrici, una che allarga il vettore del token da
64 numeri a 256 e una che lo riporta a 64, più un termine costante per
ciascuna uscita: $64 \times 256 + 256$ parametri per la prima,
$256 \times 64 + 64$ per la seconda, in tutto $33\,088$. Otto esperti ne
contano $264\,704$; il router, che ha 64 numeri per ciascuno degli otto
esperti, ne aggiunge $512$, per un totale di $265\,216$.

Ogni token, però, attraversa soltanto due esperti, cioè
$33\,088 \times 2 = 66\,176$ parametri: un quarto di quelli degli esperti,
pari alla frazione $k/N = 2/8$ degli esperti che lavorano. Lo strato contiene
quattro volte i parametri che ogni token attraversa. Il rapporto
stampato è $4{,}008$ invece di $4$ perché il totale comprende anche i $512$
parametri del router, che negli attivi non sono contati; includendoli sia al
numeratore sia al denominatore si ottiene $3{,}98$.

L'ultima riga controlla il caso $k = 1$. Se il peso resta la probabilità, come
in Switch, il router riceve un gradiente; con la rinormalizzazione il gradiente
sarebbe nullo a meno degli arrotondamenti, dell'ordine di qualche milionesimo,
e la stessa riga stamperebbe `False`.

Lo strato è intercambiabile con la FFN di un blocco Transformer, perché ha la
stessa forma in ingresso e in uscita, e quindi si inserisce in un'architettura
esistente senza doverla ridisegnare. Questa è una delle ragioni per cui la
miscela di esperti si è diffusa in fretta, insieme al guadagno di qualità a
parità di calcolo per token.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La miscela di esperti sostituisce la rete feed-forward di ogni strato, che
  contiene due terzi dei numeri che lo strato impara, con molti blocchi in
  parallelo, gli esperti, e aggiunge uno smistatore, il router, che per ogni
  parola ne sceglie pochi, uno o due nei modelli più noti. Un modello così
  non si descrive con un numero solo, ma con due: il primo dice quanto è
  grande, cioè quanta memoria occupa; il secondo quanta fatica richiede ogni
  parola, cioè quanto costa farlo scrivere. Più esperti lo rendono migliore, ma
  ognuno in più aggiunge meno del precedente.
- Lo smistatore assegna un punteggio a ciascun esperto, tiene i migliori e
  mescola le loro risposte con pesi che crescono con il punteggio (il $62\%$
  di uno, il $38\%$ dell'altro). La scelta in sé è netta, dentro o fuori, e da
  una scelta così non si impara nulla: lo smistatore migliora guardando com'è
  andata agli esperti a cui ha mandato la parola, cioè attraverso le
  proporzioni della miscela. Per questo, quando l'esperto scelto è uno solo,
  la sua proporzione resta quella calcolata su tutti: ricalcolata su di lui
  varrebbe sempre il cento per cento, e non insegnerebbe niente.
- Lasciato a sé stesso, lo smistatore collassa: manda tutto ai soliti pochi
  redattori, che lavorando migliorano ancora, mentre gli altri non toccano un
  articolo e non impareranno mai. Il rimedio è amministrativo: al numero che
  misura quanto il modello sbaglia, e che l'addestramento fa scendere, si
  aggiunge una seconda voce che cresce quando il lavoro è sbilanciato (un
  incentivo, non una garanzia). In molti modelli c'è poi un tetto agli articoli
  che un esperto accetta per turno: quelli in eccesso attraversano lo strato
  senza essere elaborati, in silenzio.
- Si risparmia fatica, non spazio: i redattori fermi prendono lo stipendio e
  occupano una scrivania anche quando non lavorano. Se stanno in edifici
  diversi, il costo si sposta sul viavai, perché ogni articolo attraversa la
  città per arrivare al suo specialista e poi torna indietro. Quando il modello
  genera il testo, il tempo passa più a portare su i faldoni che a scrivere, e
  risparmiare sulle penne non basta se il tempo lo consuma il montacarichi.
  Quanto pesi questo effetto dipende da quante richieste si elaborano insieme:
  con una alla volta il vantaggio si avverte per intero, con centinaia insieme
  sparisce, e torna solo con migliaia di richieste, abbastanza da tenere
  occupato ogni specialista.
- L'idea è del 1991 {cite}`jacobs1991adaptive`, ma allora ogni dato passava
  per tutti gli esperti, e delle loro risposte si faceva la media: era un buon
  modo di organizzare il lavoro, non di risparmiarlo. Il passo decisivo arriva
  nel 2017 {cite}`shazeer2017outrageously`, quando si calcolano solo gli
  esperti scelti; Switch Transformer {cite}`fedus2022switch` mostra poi che
  per ogni parola ne basta uno solo, purché il suo peso non venga ricalcolato
  su di lui.
- «Esperti» è una metafora comoda: le specialità che emergono seguono più la
  grammatica che l'argomento. Questi modelli sono poi più delicati da rifinire
  su compiti piccoli, ma lo sono meno se prima hanno imparato a seguire le
  istruzioni.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La miscela di esperti sostituisce la rete feed-forward di uno strato con $N$
  esperti in parallelo e un router che per ogni token ne sceglie $k$ (uno in
  Switch Transformer, due in Mixtral, otto su 256 in DeepSeek-V3). Un modello
  sparso si descrive con due numeri: i parametri totali, che determinano la
  memoria, e i parametri attivi, che determinano il calcolo per token. La
  qualità cresce meno che in proporzione ai parametri totali: la loss migliora
  come una legge di potenza nel numero di esperti {cite}`clark2022unified`.
- Il router è uno strato lineare, con
  $G(\mathbf{x}) = \operatorname{softmax}(\text{top-}k(\mathbf{W}_g \mathbf{x}))$
  e $\mathbf{y} = \sum_{i \in \text{top-}k} G(\mathbf{x})_i E_i(\mathbf{x})$.
  La selezione è discreta e non differenziabile: il gradiente arriva al router
  attraverso i pesi $G(\mathbf{x})_i$ degli esperti scelti e, con $k = 1$,
  solo se il peso non è rinormalizzato (Switch Transformer usa
  $p_{i^\ast}(\mathbf{x})$, la softmax su tutti gli $N$ punteggi).
- Senza contromisure il router collassa su pochi esperti, in un circolo che si
  rinforza da solo. Il rimedio è una loss ausiliaria $\alpha N \sum_i f_i P_i$
  {cite}`fedus2022switch`, che resta bassa quando il lavoro è distribuito in
  parti uguali e cresce quando si concentra su pochi esperti (è un incentivo,
  non una garanzia: l'argomento vale finché l’$\arg\max$ tiene allineati
  $(f_i)$ e $(P_i)$). Un eventuale tetto di capacità, $\lceil c\,kT/N \rceil$
  token per esperto, fa cadere i token in eccesso, che attraversano lo strato
  immutati grazie alla connessione residua; MegaBlocks e DeepSeek-V3 non usano
  alcun tetto.
- Si risparmia calcolo, non memoria: tutti gli esperti devono risiedere da
  qualche parte. In addestramento il costo si sposta sulla comunicazione
  (expert parallelism, all-to-all). In inferenza il limite di banda della
  generazione autoregressiva pesa di più con batch di decine o centinaia di
  token, e si attenua quando ogni esperto riceve abbastanza token da saturare
  il calcolo.
- La linea storica va dalla miscela densa del 1991 {cite}`jacobs1991adaptive`
  allo strato sparso del 2017 {cite}`shazeer2017outrageously`, fino a Switch
  Transformer {cite}`fedus2022switch`, che mostra come basti un solo esperto
  per token, se il suo peso resta la probabilità calcolata su tutti gli $N$
  esperti.
- «Esperti» è una metafora comoda: nell'analisi del routing di Mixtral la
  specializzazione segue la sintassi più che l'argomento. I modelli sparsi
  rifiniti direttamente su compiti piccoli tendono poi a sovradattarsi, ma meno
  dopo l'instruction tuning.
```
`````

Una miscela di esperti ha molti parametri e ne usa pochi per ogni token. Si può
fare anche il contrario, cioè averne pochi e usarli più volte: è l'idea del
{doc}`Loop Transformer <loop-transformer>`.
