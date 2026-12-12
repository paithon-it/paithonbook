---
titolo_ricerca: "Attenzione lineare: contesti lunghi senza il costo n²"
descrizione: "Perché l'attenzione costa quanto il quadrato della lunghezza e
  come l'attenzione lineare lo evita con una memoria di taglia fissa."
---
# Attenzione lineare

```{image} ../figures/aperture/attenzione-lineare.png
:class: pt-apertura only-light
:width: 100%
:alt: Un gomitolo aggrovigliato da cui esce un filo solo, avvolto in ordine su un rocchetto.
```

```{image} ../figures/aperture/attenzione-lineare-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un gomitolo aggrovigliato da cui esce un filo solo, avvolto in ordine su un rocchetto.
```

Centomila parole sono la lunghezza di un romanzo. Per leggerlo, un Transformer
deve confrontare ogni parola con tutte le altre, centomila per centomila, cioè
dieci miliardi di confronti; e non lo fa una volta sola, ma in ognuno degli
strati della rete, che sono decine. Nel 2020 Angelos Katharopoulos e tre
colleghi, fra la Svizzera e gli Stati Uniti, cercano un modo di aggirare questo
costo. In quel momento la comunità dell'intelligenza artificiale celebrava i
Transformer come il modello che aveva chiuso l'epoca delle reti ricorrenti,
quelle che leggono una parola alla volta. Katharopoulos e colleghi intitolano
invece il loro articolo *Transformers are RNNs*, cioè «i Transformer sono reti
ricorrenti» (RNN è la sigla inglese) {cite}`katharopoulos2020transformers`.

Nell'attenzione la somiglianza fra due parole si calcola attraverso
l'esponenziale della {doc}`softmax </Transformers/attenzione>`, la funzione che
trasforma i punteggi in pesi. Al posto dell'esponenziale si può usare una
somiglianza più semplice, cioè un prodotto scalare fra versioni trasformate
della query e della chiave. Un prodotto così si scompone in due fattori, uno
che dipende soltanto dalla query e uno che dipende soltanto dalla chiave. Con
questa scelta l'attenzione causale, quella in cui ogni parola guarda soltanto
le precedenti, si riscrive come una rete ricorrente. [Il Transformer, che aveva
appena soppiantato le reti ricorrenti, si rivela così una di loro]{.pt-matita}.

L'attenzione dei {doc}`Transformer </Transformers/overview>` comporta due costi.
Il primo è quello dei dieci miliardi di confronti del romanzo, e nasce dal fatto
che ogni parola si confronta con tutte le altre: se la lunghezza del testo
raddoppia, il lavoro quadruplica. È il cosiddetto costo *quadratico*, che si
scrive $O(n^2)$, dove $n$ è il numero di token (un token è quasi sempre una
parola o un pezzo di parola).

Il secondo costo compare durante la generazione, quando il modello scrive un
token dopo l'altro. Per non ripetere a ogni passo i calcoli già fatti, il
modello conserva, per ogni token e in ogni strato, la sua chiave (l'etichetta
con cui lo si ritrova) e il suo valore (l'informazione che porta). Questa
memoria è la *KV cache*, descritta nella {doc}`sezione sull'attenzione in
pratica </Transformers/attenzione-in-pratica>`. La cache cresce di una coppia
chiave-valore a ogni token, e lo spazio che occupa non si libera mai. Sui
contesti lunghi questa memoria, moltiplicata per il numero di richieste servite
insieme, è il primo limite alla quantità di testo che un modello riesce a
gestire.

Il titolo provocatorio dell'articolo indica una via per aggirare tutti e due i
costi. Una volta cambiata la somiglianza, l'attenzione è una rete ricorrente, e
la si può calcolare come una **ricorrenza**: a ogni token si aggiorna una
memoria di dimensione fissa, lo *stato* $\mathbf{S}_t$, a partire dal valore
che aveva al token precedente. Il lavoro torna così a crescere in modo
*lineare*, cioè proporzionale alla lunghezza (con il doppio di testo, il lavoro
è il doppio), e da qui viene il nome di **attenzione lineare** (*linear
attention*). La memoria, invece, non cresce affatto.

```{figure} ../figures/kv-cache-generazione.svg
:name: fig-kv-cache-cresce
:alt: "Quattro passi di generazione, uno sotto l'altro, sulla frase «Il gatto dorme sul». A ogni passo la fila dei riquadri si allunga di uno: il token appena prodotto è l'unico calcolato in quel passo, quelli di prima restano in cache e non si ricalcolano. A destra di ogni fila il conteggio delle coppie chiave-valore conservate, da una a quattro."
:width: 96%

La KV cache cresce senza sosta. Ogni token generato aggiunge alla cache la
propria coppia chiave-valore, che vi resta: la memoria occupata cresce con la
lunghezza del testo scritto fino a quel momento, e nessun passo la libera.
```

La {numref}`fig-kv-cache-cresce` mostra il secondo costo, quello della
generazione: la KV cache che cresce un token dopo l'altro. Una ricorrenza a
stato fisso, invece, non fa crescere nulla: comprime il passato in una memoria
di dimensione costante. Resta allora da capire quanta informazione vada perduta
in questa compressione.

## Il compromesso che tutti inseguono

Addestramento e generazione hanno costi diversi, e le architetture lineari
sfruttano proprio questa differenza.

`````{tab} Elementare

L’addestramento si fa una volta sola: il testo esiste già per intero, e il
modello lo percorre per imparare. La generazione viene dopo, quando il modello è
in uso e scrive, parola per parola, un testo che non esiste ancora; in termini
tecnici questa fase si chiama anche *inferenza*. Un modello può essere
economico in una delle due fasi e carissimo nell'altra.

Le due grandi famiglie di modelli per sequenze hanno infatti un pregio e un
difetto speculari. I Transformer si addestrano in fretta, perché guardano tutta
la frase in una volta e sfruttano a pieno le schede grafiche. Per farlo, però,
devono tenere sott'occhio tutto il testo insieme, e più il testo è lungo, più il
lavoro cresce, finché diventa insostenibile. Le vecchie reti ricorrenti si
comportano al contrario. Leggono una parola alla volta e si portano dietro un
riassunto di dimensione fissa, quindi in generazione il lavoro per ogni parola
è piccolo, e resta lo stesso anche dopo mille pagine. Il loro limite è che
procedono in sequenza, e per questo addestrarle è lento.

L'ideale sarebbe avere insieme la velocità di addestramento dei Transformer e il
basso costo in generazione delle reti ricorrenti. La richiesta sembra
contraddittoria, perché guardare tutto in una volta e procedere in sequenza sono
due modi opposti di lavorare. La via d'uscita è accorgersi che [uno stesso
calcolo si può fare in due maniere, tutto insieme quando il modello impara o
una parola alla volta quando scrive]{.pt-matita}, e il risultato non cambia. È
quello che promettono l'attenzione lineare e tutta la famiglia di ricorrenze a
cui appartiene.

`````

`````{tab} Superiore

Formalizziamo il compromesso. Siano $n$ la lunghezza della sequenza e $d$ la
dimensione di query, chiavi e valori di una testa. L'attenzione softmax costa
$O(n^2 d)$, poiché la matrice di affinità è $n \times n$; in generazione
autoregressiva, inoltre, conserva tutte le chiavi e i valori passati, e occupa
quindi una memoria che cresce linearmente con il contesto. Una rete ricorrente
il cui stato ha anch'esso dimensione $d$ costa invece $O(n d^2)$, cioè è lineare
in $n$, e il suo stato non cresce mai. Il passo $t$, però, dipende dal passo
$t-1$, e il calcolo non si può quindi parallelizzare lungo la sequenza.

[L'attenzione lineare si colloca nel punto d'incontro, perché ammette due forme
equivalenti dello stesso calcolo]{.pt-matita}. La forma *parallela* serve ad
addestrare sull'intera sequenza sfruttando le GPU, e in pratica la si suddivide
in blocchi di $B$ token, per mantenere lineare il costo. La forma *ricorrente*
serve a generare con costo e memoria costanti per token, senza una *cache* che
cresce. La tabella confronta i costi del solo mescolamento fra token, per una
testa di dimensione $d$; le proiezioni che producono query, chiavi e valori
hanno lo stesso costo in tutti i casi. I «passi in sequenza» sono quelli che
devono aspettare la fine del precedente, cioè il lavoro che una GPU non può
svolgere in parallelo.

| | addestramento: lavoro | addestramento: passi in sequenza | generazione: lavoro per token | generazione: memoria |
| :--- | :--- | :--- | :--- | :--- |
| attenzione softmax, con KV cache | $O(n^2 d)$ | $O(1)$ | $O(n d)$ | $O(n d)$ |
| rete ricorrente, stato vettoriale di dimensione $d$ | $O(n d^2)$ | $n$ | $O(d^2)$ | $O(d)$ |
| attenzione lineare, forma ricorrente | $O(n d^2)$ | $n$ | $O(d^2)$ | $O(d^2)$ |
| attenzione lineare, a blocchi di $B$ token | $O(nBd + nd^2)$ | $n/B$ | $O(d^2)$ | $O(d^2)$ |

Le architetture lineari e gli {doc}`State Space Model
</StateSpaceModel/overview>` cercano, con mezzi diversi, proprio questa
proprietà: in addestramento il lavoro lineare e i pochi passi in sequenza della
forma a blocchi, in generazione il costo fisso per token della forma ricorrente.

`````

## Una sola ricorrenza, molti modelli

L'attenzione lineare e gli {doc}`State Space Model </StateSpaceModel/overview>`
(in italiano modelli a spazio degli stati) hanno la stessa struttura, anche se
i secondi ci arrivano partendo dai sistemi dinamici. Quasi tutti questi modelli
conservano uno stato di dimensione fissa e a ogni token lo riscrivono come
somma di due termini: la parte dello stato precedente che sopravvive e il
contributo che il token scrive. [Si distinguono soprattutto per la regola con
cui lo stato precedente sopravvive]{.pt-matita}, a seconda che il modello si
limiti ad accumulare, impari a dimenticare o corregga ciò che è già scritto.
Passare dall'attenzione lineare a RetNet, a Mamba-2 o a DeltaNet significa
cambiare quella regola. Fa eccezione la cella sLSTM di xLSTM, la cui ricorrenza
non è lineare: la si incontra nella sezione sulle {doc}`architetture lineari
</AttenzioneLineare/architetture-lineari>`.

`````{tab} Elementare

Lo stato è una tabella di numeri, con righe e colonne, che ha sempre la stessa
dimensione (in matematica una tabella così si chiama *matrice*). Con le reti
ricorrenti dei {doc}`modelli di sequenza
</NaturalLanguageProcessing/modelli-sequenza>` lo stato si chiamava il riassunto
di ciò che si è letto fino a quel punto, e il nome è giusto solo a metà: un
riassunto fa pensare a un foglio con delle frasi scritte sopra, mentre qui non
ci sono frasi, ma soltanto numeri.

Può sembrare strano che una tabella di numeri contenga delle parole. Dentro un
modello, però, una parola è una fila di qualche centinaio di numeri, e le
posizioni di quella fila si chiamano *canali*.
Anche l'etichetta e l'informazione di una parola, cioè la sua chiave e il suo
valore, sono due file di numeri, ricavate dalla parola stessa. «Scrivere nello
stato», quindi, vuol dire sommare dei numeri alle caselle della tabella, e
«rileggerlo» vuol dire rifare dei calcoli.

In questo modo ogni parola che passa deposita un'associazione, «a questa
etichetta corrisponde questa informazione», che si somma a ciò che è già scritto
invece di occupare una riga nuova. Ecco perché la memoria non cresce: cambiano i
numeri dentro le caselle, ma il numero delle caselle resta lo stesso.

Ogni parola compie due operazioni sullo stato. La prima stabilisce che cosa
succede ai numeri già scritti: possono restare com'erano, possono affievolirsi
tutti un poco, oppure si può tornare su un'associazione sbagliata e correggerla.
La seconda deposita l'associazione della parola appena letta. Il modo di
depositare cambia poco da un modello all'altro, e al più si regola la quantità
depositata. Ciò che si fa dei numeri già scritti, invece, cambia parecchio, ed è
soprattutto questo a distinguere i modelli fra loro.

`````

`````{tab} Superiore

Questi modelli sono **reti ricorrenti lineari** con uno stato di dimensione
fissa, aggiornato a ogni token da una ricorrenza della forma

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\,(\text{transizione}_t) + (\text{scrittura}_t).
$$

Lo stato $\mathbf{S}_t$ è una piccola matrice (una memoria che associa chiavi a
valori), e il pedice $t$ indica il passo, cioè il token appena letto. In questa
notazione $\mathbf{S}_{t-1}$ è la memoria al passo precedente, la *transizione*
stabilisce che cosa ne sopravvive e la *scrittura* è il contributo del token
corrente. Il fattore di transizione è l'elemento che più distingue un modello
dall'altro. Il termine di scrittura varia meno: al più lo moltiplica un fattore
scalare ($\beta_t$ nella delta rule, $i_t$ nella cella mLSTM di xLSTM), oppure,
come in RWKV-7, la chiave con cui si scrive è diversa da quella con cui si
cancella.

`````

## Una memoria di taglia fissa

In questo capitolo il percorso ha tre tappe. La prima, {doc}`dalla softmax alla
ricorrenza </AttenzioneLineare/dalla-softmax-alla-ricorrenza>`, mostra come va
cambiata la somiglianza fra query e chiave (il *trucco del kernel*) perché il
lavoro smetta di crescere con il quadrato della lunghezza. Spiega poi come il
calcolo diventi una ricorrenza con uno stato di dimensione fissa, e perché uno
stato che sa soltanto sommare si confonde presto: le associazioni scritte si
sovrappongono fin dall'inizio, e bastano poche voci perché nello stato non si
legga più niente di preciso.

La seconda tappa, {doc}`scrivere meglio nella memoria
</AttenzioneLineare/scrivere-nella-memoria>`, presenta i due rimedi: il *gate*,
che lascia sbiadire ciò che è vecchio, e la *delta rule*, che prima di scrivere
corregge ciò che c'è già. La stessa sezione li riassume in una tabella che
mette a confronto i modelli. La terza tappa, dedicata alle {doc}`architetture
lineari </AttenzioneLineare/architetture-lineari>`, ricompone questi elementi
in tre modelli completi: RetNet, RWKV e xLSTM. Il percorso si chiude con un
{doc}`notebook </AttenzioneLineare/linear-attention-ricorrenza>`, una pagina di
codice da eseguire, che calcola lo stesso strato nei due modi, tutto insieme e
una parola alla volta, e controlla che i risultati coincidano.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Si può cambiare il modo di misurare quanto due parole si somigliano, usando
  al posto della softmax un calcolo che si scompone in un pezzo per ciascuna
  delle due parole. Con questo cambiamento il Transformer che scrive, in cui
  ogni parola guarda soltanto quelle venute prima, si rivela una rete
  ricorrente {cite}`katharopoulos2020transformers`: legge una parola alla volta
  e si porta dietro una memoria di dimensione sempre uguale, lo stato.
- È il modo di aggirare i due costi che i Transformer
  sostengono sui testi lunghi: il lavoro, che cresce molto più in fretta della
  lunghezza (se il testo raddoppia, quadruplica), e la KV cache, la memoria di
  appoggio che si allunga a ogni parola generata. L'attenzione si dice
  lineare in questo senso: il lavoro torna a essere proporzionale alla
  lunghezza, il doppio di testo per il doppio di lavoro, e la memoria non si
  allunga affatto.
- Tutta la famiglia insegue lo stesso compromesso: la velocità di addestramento
  dei Transformer (quando il modello impara, e il testo c'è già tutto) *e* il
  basso costo in generazione delle vecchie reti ricorrenti (quando il modello
  scrive, una parola alla volta). Il compromesso è possibile perché lo stesso
  calcolo si può fare in due modi equivalenti, tutto insieme oppure una parola
  alla volta.
- L'attenzione lineare e gli State Space Model hanno una struttura comune:
  quasi tutti questi modelli tengono uno stato di dimensione fissa e lo
  aggiornano a ogni parola. A distinguerli è soprattutto il modo di trattare
  ciò che nello stato c'era già: c'è chi si limita ad aggiungere, chi impara a
  dimenticare e chi corregge ciò che è già scritto.
- Il percorso: prima come l'attenzione diventa economica, poi come si scrive
  meglio nello stato (dimenticando e correggendo), infine le architetture
  concrete (RetNet, RWKV, xLSTM).
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Se all'esponenziale della softmax si sostituisce una somiglianza che si
  fattorizza,
  $\text{sim}(\mathbf{q},\mathbf{k}) = \phi(\mathbf{q})^\top\phi(\mathbf{k})$,
  l'attenzione causale diventa una rete ricorrente a stato fisso
  {cite}`katharopoulos2020transformers`. È questa la via per aggirare il costo
  quadratico e la KV cache crescente dei Transformer.
- Tutta la famiglia insegue lo stesso compromesso: addestramento parallelo come
  i Transformer *e* inferenza a memoria costante come le RNN. Lo rendono
  possibile due forme equivalenti dello stesso calcolo, la parallela e la
  ricorrente.
- L'attenzione lineare e gli State Space Model hanno in comune la forma di RNN
  lineari con stato di dimensione fissa, $\mathbf{S}_t =
  \mathbf{S}_{t-1}\,(\text{transizione}_t) + (\text{scrittura}_t)$, e si
  distinguono soprattutto per la transizione di stato: la scrittura cambia al
  più per un fattore scalare, o per una chiave di scrittura diversa da quella
  di rimozione. Fa eccezione la sLSTM di xLSTM, che è ricorrente non lineare.
  Non hanno questa forma nemmeno la RWKV-4, a stato vettoriale, né S4 e
  Mamba-1, il cui decadimento cambia da canale a canale e non si scrive come un
  fattore a destra.
- Il percorso va dall'attenzione lineare (kernel e ricorrenza) a come scrivere
  meglio nella memoria (gate e delta rule), fino alle architetture concrete
  (RetNet, RWKV, xLSTM).
```

`````
