---
titolo_ricerca: "Cache KV e attenzione multi-testa in pratica"
descrizione: "Come si usa l'attenzione quando il modello genera testo: la cache
  KV, le varianti da MHA a MLA, che cosa costa in memoria e gli errori più
  comuni."
---
# L'attenzione in pratica

Nel novembre del 2019 esce un articolo di nove pagine, firmato da una sola
persona, dal titolo *Fast Transformer Decoding: One Write-Head is All You
Need* {cite}`shazeer2019fast`. Il titolo riprende di proposito quello
dell'articolo del 2017: l'autore è Noam Shazeer, che di quell'articolo era il
secondo firmatario. Due anni dopo aver scritto che l'attenzione è tutto ciò che
serve, riprende la stessa espressione per dire che, al momento di generare, per
le chiavi e i valori basta una sola testa. La formula dell'attenzione non
cambia; cambiano la memoria che richiede e il modo in cui la si esegue.

Lo stesso strato di attenzione lavora in due regimi: durante l'addestramento
elabora tutta la sequenza insieme, durante la generazione un token alla volta.
I costi dei due regimi sono molto diversi, e tenerli distinti permette di
valutare con precisione ciò che si dice dell'attenzione: che sia quadratica, che
richieda molta memoria, che condividere le teste ne faccia risparmiare.

## Addestrare e generare: due regimi della stessa formula

Un modello che genera testo lo fa in modo **autoregressivo**: produce un token,
lo aggiunge all'ingresso e, a partire dalla sequenza così allungata, produce il
token successivo. La
{doc}`sezione sulla struttura del Transformer <architettura>` ha introdotto la
maschera causale che rende possibile questo modo di procedere, e dalla maschera
discendono i costi dei due regimi.

`````{tab} Elementare
Un correttore di bozze e uno scrittore lavorano sullo stesso testo con due ritmi
opposti. Il correttore ha davanti il testo finito: può guardare la pagina tutta
insieme e lavorare su tutte le parole nello stesso momento. Lo scrittore invece
non può farlo, perché la parola numero venti non esiste finché non ha scritto la
diciannovesima, e quindi deve procedere una parola alla volta.

L'addestramento somiglia al lavoro del correttore. Il testo è già tutto
disponibile, e il modello lo elabora in un colpo solo. Il divieto di guardare
avanti, che per lo scrittore nasce dal tempo, qui lo impone la maschera. La
generazione somiglia invece al lavoro dello scrittore, e nessun accorgimento può
renderla parallela: le parole che il modello non ha ancora prodotto non esistono
da nessuna parte.

Procedere una parola alla volta nasconde però uno spreco: se a ogni parola
nuova il modello rifacesse tutto il lavoro, per una risposta di mille parole
dovrebbe rileggere il testo da capo mille volte. Alla parola numero mille
ricalcolerebbe per la millesima volta risultati già ottenuti quando la prima
parola era appena uscita. Eppure quei risultati non sono cambiati, perché
nessuna parola può guardare avanti: ciò che il modello ricava dalla parola
numero tre è lo stesso sia quando la frase finisce lì sia quando è lunga mille.

Per evitare lo spreco, di ogni parola si conservano l'etichetta con cui la
parola si fa trovare e l'informazione che consegna a chi la sceglie, perché a
queste attingeranno tutte le parole successive. La domanda che la parola ha
posto, invece, non si conserva: serviva soltanto a quella parola in quel
momento, e una volta ottenuta la risposta si butta.

[Il lavoro già fatto si può riusare finché vale il divieto di guardare
avanti]{.pt-matita}. Se ogni parola potesse tener conto anche di quelle che
verranno, aggiungerne una in fondo cambierebbe l'etichetta di tutte le altre, e
a ogni parola nuova il lavoro andrebbe rifatto da capo. Così sono fatte le
macchine a cui il divieto non si applica, quelle che leggono un testo già
scritto per capirlo e non per continuarlo: lì ogni parola tiene conto anche di
quelle che la seguono. La traduzione è un caso a parte, perché il modello legge
la frase da tradurre una volta sola, e le etichette e le informazioni che ne
ricava restano valide per tutta la traduzione.
`````

`````{tab} Superiore
Sia $T$ la lunghezza del prefisso già elaborato. Consideriamo i due regimi in
cui si invoca lo stesso strato: differiscono per la forma delle matrici su cui
opera.

Nell’**elaborazione a prefisso pieno**, che si ha in addestramento oppure nella
fase di *prefill* di un prompt, si trattano insieme molte posizioni di query. In
questo regime $L = S = T$, la matrice dei punteggi è $T \times T$ e il calcolo è
un prodotto denso fra matrici, particolarmente adatto all'hardware parallelo. La
maschera causale garantisce che il risultato coincida con quello che si
otterrebbe elaborando le posizioni una per una.

Nella **decodifica incrementale** arriva invece un token alla volta, per cui
$L = 1$ (o poche righe, con la decodifica speculativa) e $S = T + 1$. La
matrice dei punteggi ha una riga sola, e il collo di bottiglia si sposta dal
calcolo alla banda di memoria.

La decodifica incrementale può riusare il lavoro già svolto grazie alla
struttura della maschera, non a un'euristica. Con l'attenzione causale, [la
rappresentazione della posizione $j$ a ogni strato dipende solo dalle posizioni
$\le j$]{.pt-matita}. Ne segue che $\mathbf{k}_j$ e $\mathbf{v}_j$, proiezioni
lineari di quella rappresentazione, sono determinati non appena il token $j$ è
stato elaborato, e non cambiano quando la sequenza si allunga. Formalmente,
$\mathbf{k}_j = \mathbf{W}^{K\top} \mathbf{h}_j^{(\ell)}$ con
$\mathbf{h}_j^{(\ell)} = f^{(\ell)}(\mathbf{x}_{1:j})$, che non dipende da
$\mathbf{x}_{>j}$.

Anche la query $\mathbf{q}_t$ è determinata non appena il token $t$ è stato
elaborato, ma non si conserva: serve a calcolare la riga $t$ della matrice dei
pesi, si esaurisce in quel prodotto e nessun passo successivo la usa più.
Chiavi e valori sono stabili quanto la query; ciò che li distingue è il riuso,
perché tutte le query successive li rileggeranno. Conservare $\mathbf{Q}$
significherebbe dunque occupare memoria con un oggetto che nessuno consulterà
più.

Si noti che la garanzia riguarda l'attenzione causale. In un encoder
bidirezionale la rappresentazione di ogni posizione, dal secondo strato in su,
dipende anche dalle posizioni successive, quindi aggiungere un token invalida le
chiavi e i valori già calcolati in quegli strati. Al primo strato, invece,
chiavi e valori dipendono soltanto dall'embedding del loro token. Un caso a
parte è la cross-attention di un modello encoder-decoder: chiavi e valori
provengono dall'uscita dell'encoder, che si calcola una volta sola, e restano
fissi per tutta la generazione, per cui la loro cache non cresce.
`````

## La cache KV, come struttura dati

Da questa possibilità di riuso nasce la KV cache, incontrata nella
{doc}`sezione sulla FlashAttention </GPU/flash-attention>`: è la memoria in cui
si conservano le chiavi (K) e i valori (V) già calcolati, e ogni sistema di
inferenza la usa per generare testo. Per ogni strato e per ogni testa di chiave
e valore, la cache è una coppia di matrici che cresce di una riga per ogni token
elaborato.

`````{tab} Elementare
Il palazzo tiene un taccuino per ogni piano e per ogni lettore. Ogni volta che
il modello elabora una parola nuova, vi scrive due righe: l'etichetta con cui
quella parola si farà trovare e l'informazione che consegnerà a chi la sceglie.
Le righe già scritte non si correggono e non si cancellano mai, se ne aggiungono
soltanto di nuove: è l'opposto del taccuino della LSTM, che aveva una pagina
sola e per fare posto doveva cancellare. Per elaborare la parola nuova bastano
le righe già scritte: la domanda che quella parola pone si confronta con tutte
le etichette del taccuino, e il miscuglio si prepara con le informazioni scritte
accanto a ciascuna.

Senza taccuino, a ogni parola nuova bisognerebbe ricavare di nuovo l'etichetta
e l'informazione di tutte le parole precedenti; con il taccuino se ne ricavano
soltanto due, quelle della parola nuova, perché le altre sono già scritte.

[Il taccuino, però, non elimina il confronto]{.pt-matita}. La parola nuova deve
comunque confrontare la sua domanda con tutte le etichette scritte fino a
quel momento, quindi il lavoro per ogni parola cresce con il testo: la millesima
parola si confronta con mille etichette, la duemillesima con duemila. Chi
afferma che il taccuino rende gratuita la scrittura guarda soltanto al lavoro
che si risparmia, e dimentica quello che resta.

C'è anche il problema dello spazio, che diventa evidente in una conversazione
lunga. Un palazzo moderno, ad esempio, è molto più alto di quello del 2017: ha
trentadue piani con trentadue lettori per piano, cioè circa mille taccuini. Ogni
taccuino contiene due righe per ogni parola scritta, e ogni riga è fatta di
centoventotto numeri da due byte. Moltiplicando mille taccuini per due righe,
per centoventotto numeri e per due byte si ottiene circa mezzo megabyte per
parola, e una conversazione da ottomila parole occupa più di quattro gigabyte.

A ogni parola nuova, poi, tutto questo materiale va riletto, insieme ai numeri
del modello stesso: più i taccuini sono grossi, più tempo ci vuole a scrivere
ogni parola.
`````

`````{tab} Superiore
Per ogni strato $\ell$ e per ogni testa di chiave-valore, la cache contiene due
matrici, che crescono aggiungendo una riga alla volta:

$$
\mathbf{K}^{(\ell)} \in \mathbb{R}^{T \times d_k}, \qquad
\mathbf{V}^{(\ell)} \in \mathbb{R}^{T \times d_v} .
$$

Al passo $t$ lo strato calcola $\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t$ per
il solo token nuovo, aggiunge $\mathbf{k}_t$ e $\mathbf{v}_t$ in coda alle
rispettive matrici e calcola l'attenzione della sola riga $\mathbf{q}_t$
rispetto alle $t$ righe accumulate. È il caso tipico in cui $L \neq S$: la
matrice dei punteggi è $1 \times t$ invece di $t \times t$.

Sommando su tutti gli strati, il numero di elementi conservati per ogni token è

$$
2 \, n_{\text{strati}} \, h_{kv} \, d_k ,
$$

dove il fattore $2$ conta chiavi e valori, $n_{\text{strati}}$ è il numero degli
strati (da non confondere con l'indice $\ell$, che ne individua uno), $h_{kv}$ è
il numero di teste di chiave-valore e $d_k$ la dimensione di ciascuna testa; qui
e nel seguito si assume $d_v = d_k$, come in quasi tutte le implementazioni. Per
ottenere l'occupazione in byte si moltiplica per la dimensione del tipo
numerico. Si noti che il numero delle teste di query non compare
nell'espressione: le varianti nate per ridurre la cache (MQA, GQA e MLA)
sfruttano proprio questa indipendenza.

Il costo di calcolo per token e per strato è la somma di due termini di natura
diversa: $O(t\, d)$ per l'attenzione rispetto al prefisso e $O(d^2)$ per le
proiezioni e la rete feed-forward, con $d = d_{\text{model}}$. Il secondo
termine non dipende dalla lunghezza, mentre il primo cresce linearmente con il
numero di token già elaborati. Sommando sui passi, la generazione di $n$ token
ha quindi costo $O(n^2 d + n\, d^2)$ per strato, contro l’$O(n^3 d + n^2 d^2)$
che si avrebbe rifacendo da capo la passata in avanti a ogni passo.

[La cache riusa le proiezioni già calcolate, ma non elimina l'interazione con
il prefisso]{.pt-matita}. Di conseguenza l'affermazione «la cache rende la
decodifica a costo costante» è falsa per l'attenzione densa.

In decodifica, inoltre, a determinare il tempo è la lettura della memoria più
che il calcolo. Servendo una richiesta alla volta, per ogni token generato si
rileggono dalla memoria tutti i pesi del modello e tutta la cache, quindi il
tempo per token è almeno

$$
t_{\text{token}} \;\gtrsim\; \frac{b_{\text{pesi}} + b_{\text{KV}}\,T}{B},
$$

dove $b_{\text{pesi}}$ sono i byte dei pesi, $b_{\text{KV}}$ i byte di cache
per token ($2\,n_{\text{strati}}\,h_{kv}\,d_k$ elementi, moltiplicati per la
dimensione del tipo numerico), $T$ la lunghezza del contesto e $B$ la banda
della memoria. La disuguaglianza esprime il collo di bottiglia sulla banda
tipico della decodifica incrementale, e il contributo della cache alla somma
cresce con $T$. Con $R$ richieste servite insieme, ciascuna con contesto $T$, la
cache occupa $R\,T\,b_{\text{KV}}$ byte, mentre i pesi, che le richieste
condividono, restano gli stessi.
`````

Per convincersi che le due strade, il prefisso pieno e la decodifica con la
cache, danno lo stesso risultato, il modo più rapido è eseguirle entrambe. Il
codice costruisce uno strato di attenzione causale con pesi casuali, lo esegue
prima sulla sequenza intera e poi un token alla volta con la cache, e confronta
le due uscite. La funzione `attenzione` è la stessa in entrambi i casi,
chiamata con matrici di forma diversa.

```python
import torch

torch.manual_seed(0)
d_model, d_k, T = 16, 4, 6
W_Q, W_K, W_V = (torch.randn(d_model, d_k) / d_k**0.5 for _ in range(3))
X = torch.randn(T, d_model)          # i sei token del prefisso

def attenzione(Q, K, V):
    """Attenzione causale con L query e S chiavi, allineate a destra:
    l'ultima query vede tutte le S chiavi."""
    L, S = Q.shape[0], K.shape[0]
    punteggi = Q @ K.T / Q.shape[-1] ** 0.5
    vietato = torch.triu(torch.ones(L, S, dtype=torch.bool), diagonal=S - L + 1)
    return torch.softmax(punteggi.masked_fill(vietato, float("-inf")), -1) @ V

# 1) tutto il prefisso in un colpo: L = S = 6, matrice quadrata
O_pieno = attenzione(X @ W_Q, X @ W_K, X @ W_V)

# 2) un token per volta, con la cache: L = 1, S che cresce
K_cache, V_cache, uscite = torch.empty(0, d_k), torch.empty(0, d_k), []
for t in range(T):
    x_t = X[t:t+1]                                # il solo token nuovo
    K_cache = torch.cat([K_cache, x_t @ W_K])     # la cache cresce di una riga
    V_cache = torch.cat([V_cache, x_t @ W_V])     # la query non si conserva
    uscite.append(attenzione(x_t @ W_Q, K_cache, V_cache))
O_cache = torch.cat(uscite)

print("cache dopo sei token:", tuple(K_cache.shape), tuple(V_cache.shape))
print("le due strade coincidono:", torch.allclose(O_pieno, O_cache, atol=1e-5))
```

```text
cache dopo sei token: (6, 4) (6, 4)
le due strade coincidono: True
```

Si noti che la maschera dipende dalle due lunghezze, $L$ query e $S$ chiavi, e
allinea le query a destra, in modo che l'ultima veda tutte le chiavi: nel caso
quadrato è il consueto triangolo, mentre con una query sola non vieta niente. È
questo allineamento, necessario per generare (nel codice `diagonal=S - L + 1`),
a permettere alla stessa funzione di servire entrambi i regimi. Nel ciclo le
uniche righe che scrivono nella cache sono le due che la allungano, mentre
della query $\mathbf{q}_t$ non resta traccia.

## Quante teste per le chiavi: da MHA a MLA

[La dimensione della cache dipende dal numero di teste di chiave e valore, e
non da quello delle teste di query]{.pt-matita}. Su questa osservazione si
fondano tre varianti della *multi-head attention* originale (MHA), proposte a
partire dal 2019, che riducono la cache in modi diversi: la *multi-query
attention* (MQA), la *grouped-query attention* (GQA) e la *multi-head latent
attention* (MLA). La {numref}`fig-teste-e-taccuini` le mette una accanto
all'altra.

```{figure} ../figures/i-lettori-restano-otto.svg
:name: fig-teste-e-taccuini
:alt: "Quattro schemi affiancati, uno per formulazione. In ciascuno, in alto, la stessa fila di otto pallini: i lettori, cioè le teste di query. Sotto, i taccuini di chiave e valore, e una linea porta ogni lettore al taccuino che consulta. In MHA i taccuini sono otto, uno per lettore. In GQA sono due, ciascuno condiviso da quattro lettori, e lo spazio scende a un quarto. In MQA è uno solo, letto da tutti e otto, e lo spazio scende a un ottavo. In MLA è ancora uno, letto da tutti e otto, ma tratteggiato perché dentro c'è un riassunto stenografato, e accanto sta una striscia ocra a parte che porta il segnale dell'ordine delle parole. La fila di otto pallini in cima resta identica nei quattro schemi."
:width: 100%

Le quattro formulazioni, una accanto all'altra. In alto, in tutte e quattro,
la stessa fila di otto teste di query, i lettori; sotto, i taccuini, cioè le
cache di chiave e valore che ciascuna testa consulta. MHA ne dà uno a testa,
GQA uno per gruppo, MQA uno per tutti; MLA ne tiene uno solo come MQA, ma
dentro ci scrive un riassunto compresso, e lascia fuori il segnale dell'ordine
delle parole, su una striscia a parte. La larghezza di un taccuino dice a
quante teste serve, non quanto occupa.
```

`````{tab} Elementare
Torniamo al palazzo del 2017, che ha otto lettori per piano: con numeri piccoli
il ragionamento si segue meglio. Finora ogni lettore teneva il proprio
taccuino, e quindi per ogni parola e per ogni piano si scrivevano otto etichette
e otto informazioni. È la formulazione che i testi chiamano MHA. I lettori,
però, si distinguono per le domande che pongono, e non per il materiale che
consultano. Perché, allora, non farli leggere dallo stesso taccuino?

La soluzione estrema, MQA, porta questa idea fino in fondo: in ogni piano c'è
un solo taccuino, a cui attingono tutti e otto i lettori, ciascuno con le sue
domande. Lo spazio si divide per il numero dei lettori e la scrittura
diventa molto più rapida. Si perde però qualcosa in qualità, perché otto punti
di vista che prima consultavano appunti diversi ora consultano gli stessi.

La soluzione intermedia, GQA, divide i lettori in gruppi, qui due gruppi da
quattro, e dà un taccuino a ogni gruppo. Il numero dei gruppi stabilisce in
quale punto ci si colloca fra i due estremi. Quasi tutti i palazzi recenti
l'hanno adottata, per due ragioni di uguale peso. La prima è che, nelle prove di
chi l'ha proposta, con pochi gruppi la perdita di qualità resta piccola. La
seconda è che un palazzo già costruito, con un taccuino per ogni lettore, si può
convertire ai gruppi senza demolirlo: si fondono gli appunti dei lettori di uno
stesso gruppo facendone la media, si rimette a punto il tutto per un ventesimo
del tempo impiegato a costruirlo, e il palazzo riapre.

MLA segue un'altra strada: invece di far leggere a più lettori lo stesso
taccuino, cambia ciò che vi si annota. Al posto delle etichette e delle
informazioni scritte per esteso, nel taccuino si scrive un riassunto compatto,
da cui le une e le altre si ricostruiscono quando servono. È un taccuino di
appunti stenografati, che occupa una frazione dello spazio e che, nelle prove di
chi l'ha inventato, non fa leggere peggio dei taccuini separati. Resta una
difficoltà, che riguarda l'ordine delle parole: questa informazione va tenuta
fuori dal riassunto, su una riga a parte, altrimenti il risparmio svanisce.

Contrariamente a quanto si sente dire, nessuna di queste soluzioni riduce il
numero dei lettori. Le domande restano otto, e otto restano i punti di vista:
ciò che si condivide o si comprime è il materiale che i lettori consultano.
`````

`````{tab} Superiore
MHA, MQA e GQA si distinguono per il rapporto fra $h_{kv}$ e $h_q$; MLA, invece,
cambia l'oggetto conservato.

**Multi-head attention (MHA)**. È la formulazione originale, con
$h_{kv} = h_q$: a ogni testa di query corrispondono una proiezione di chiave e
una di valore. La cache per token contiene $2\,n_{\text{strati}}\,h_q\,d_k$
elementi.

**Multi-query attention (MQA)** {cite}`shazeer2019fast`. In questa variante
$h_{kv} = 1$: tutte le teste di query condividono un'unica testa di chiave e
un'unica testa di valore. La cache si riduce di un fattore $h_q$, e con essa la
banda di memoria richiesta a ogni passo di decodifica, ma la qualità peggiora
rispetto a MHA.

**Grouped-query attention (GQA)** {cite}`ainslie2023gqa`. Qui
$1 < h_{kv} < h_q$: le teste di query sono suddivise in $h_{kv}$ gruppi, e ogni
gruppo condivide una testa di chiave-valore. Il numero di gruppi è
l'iperparametro che colloca il modello fra i due estremi, e gli autori mostrano
che con pochi gruppi si raggiunge quasi la velocità di MQA restando vicini alla
qualità di MHA. Lo stesso lavoro contiene anche il risultato che ne ha favorito
l'adozione: un modello già addestrato con MHA si converte con un addestramento
supplementare (*uptraining*) pari al 5% del calcolo del pre-addestramento
originale. La conversione comincia sostituendo le proiezioni di chiave e valore
di ciascun gruppo con la loro media, una scelta che negli esperimenti degli
autori funziona meglio sia di tenere una testa sola sia di ripartire da pesi
casuali.

**Multi-head latent attention (MLA)**, introdotta con DeepSeek-V2
{cite}`deepseekv2`. Una compressione congiunta a rango basso produce un latente
$\mathbf{c}^{KV}_t = \mathbf{W}^{DKV}\mathbf{h}_t \in \mathbb{R}^{d_c}$, con
$d_c \ll h_q d_k$, dal quale due proiezioni apprese ricostruiscono chiavi e
valori. In decodifica si conserva soltanto il latente, e le matrici di
ricostruzione si assorbono in $\mathbf{W}^Q$ e $\mathbf{W}^O$: di conseguenza
chiavi e valori per esteso non vengono nemmeno materializzati.

Questa compressione, però, è incompatibile con la RoPE. Se la si applicasse
alle chiavi ricostruite, fra $\mathbf{W}^Q$ e la matrice di ricostruzione si
troverebbe una matrice di rotazione che dipende dalla posizione corrente, e
l'assorbimento non sarebbe più possibile. DeepSeek-V2 risolve il problema con
una **RoPE disaccoppiata** (*decoupled RoPE*): una componente di chiave
separata, condivisa fra le teste, che porta il segnale posizionale. La cache
contiene quindi il latente e questa componente, cioè
$(d_c + d_k^R)\,n_{\text{strati}}$ elementi per token.

| formulazione | elementi in cache per token | teste di chiave-valore |
|---|---|---|
| MHA | $2\,n_{\text{strati}}\,h_q\,d_k$ | quante quelle di query |
| GQA | $2\,n_{\text{strati}}\,h_{kv}\,d_k$ | un numero intermedio |
| MQA | $2\,n_{\text{strati}}\,d_k$ | una |
| MLA | $(d_c + d_k^R)\,n_{\text{strati}}$ | altra formulazione |

Con i valori di DeepSeek-V2 ($d_c = 4 d_k$, $d_k^R = d_k/2$) la cache di MLA
equivale a quella di un GQA con 2,25 gruppi. MLA, tuttavia, non si riduce a un
GQA con meno teste, perché cambia l'oggetto conservato e l'algebra delle
proiezioni usata in inferenza.

Gli stessi autori confrontano le formulazioni su modelli densi da circa 7
miliardi di parametri: MHA supera sia GQA con otto gruppi sia MQA su BBH, MMLU,
C-Eval e CMMLU (su MMLU 45,2 contro 41,2 e 37,9). Condividere le teste, dunque,
peggiora la qualità, e i benchmark difficili lo mostrano. Quanto alla qualità di
MLA, nei loro esperimenti, con una cache pari al 14% (scala piccola) e al 4%
(scala grande) di quella di MHA, l'architettura supera MHA su quattro benchmark
e su due scale di modelli a esperti, con la sola eccezione di C-Eval sulla scala
piccola. Restano però due riserve: il risultato è stato ottenuto da chi ha
progettato il modello, e l'implementazione è più complessa, perché richiede la
RoPE disaccoppiata e l'assorbimento delle matrici.

Si noti, infine, che nessuna delle tre varianti modifica il numero delle teste
di query, né quindi la molteplicità dei sottospazi in cui il modello calcola le
compatibilità: ciò che si condivide o si comprime è soltanto la rappresentazione
conservata.
`````

Consideriamo un modello di dimensioni ordinarie, con trentadue strati,
trentadue teste di query e $d_k = 128$, quindi $d_{\text{model}} = 4096$, e con
chiavi e valori a 16 bit. Il codice calcola quanta memoria richiede la cache per
ogni token e per una finestra di ottomila token; calcola poi, a finestra piena,
quale frazione dei byte da rileggere a ogni token generato appartiene alla
cache.

```python
strati, teste_q, d_k, byte, contesto = 32, 32, 128, 2, 8192
pesi = 7e9 * byte                    # sette miliardi di parametri, a 16 bit

varianti = [
    (f"MHA   (h_kv = {teste_q})",       2 * strati * teste_q * d_k),
    ("GQA   (h_kv = 8)",                2 * strati * 8 * d_k),
    ("MQA   (h_kv = 1)",                2 * strati * 1 * d_k),
    ("MLA   (d_c = 4 d_k, d_R = d_k/2)", strati * (4 * d_k + d_k // 2)),
]

# per ogni token generato si rileggono i pesi e tutta la cache
print(f"{'variante':34}{'KiB/token':>11}{'GiB a 8192':>12}{'cache/letti':>13}")
for nome, elementi in varianti:
    per_token = elementi * byte
    cache = per_token * contesto
    print(f"{nome:34}{per_token/1024:11.0f}{cache/1024**3:12.2f}"
          f"{cache/(cache + pesi):13.1%}")
print(f"\npesi del modello: {pesi/1024**3:.1f} GiB")
```

```text
variante                            KiB/token  GiB a 8192  cache/letti
MHA   (h_kv = 32)                         512        4.00        23.5%
GQA   (h_kv = 8)                          128        1.00         7.1%
MQA   (h_kv = 1)                           16        0.12         0.9%
MLA   (d_c = 4 d_k, d_R = d_k/2)           36        0.28         2.1%

pesi del modello: 13.0 GiB
```

Con MHA, dunque, una sola conversazione da ottomila token occupa 4 GiB di cache,
a fronte dei 13 occupati dai pesi. Con quattro richieste servite insieme la
cache supera il modello, e già con una sola richiesta, a finestra piena, quasi
un quarto dei byte da rileggere a ogni token generato appartiene alla cache. Il
caso GQA spiega perché questa variante si trovi in quasi tutti i modelli
recenti, dato che con otto teste di chiave-valore la cache scende a un quarto;
il caso MLA spiega perché, per un problema di memoria, si sia arrivati a
cambiare la formulazione stessa dell'attenzione. La
{doc}`sezione sui grandi modelli linguistici <llm>` riprende poi il caso MHA, in
cui ogni testa di query tiene le sue chiavi, per analizzare un modello da sette
miliardi di parametri: mezzo megabyte di cache per token.

## Che cosa è quadratico, e di quale risorsa si parla

Il {doc}`confronto coi modelli precedenti <confronti>` ha distinto il tempo
dalla memoria. La distinzione va spinta oltre, perché la parola «quadratico» si
riferisce a grandezze diverse, che i discorsi sui costi trattano spesso come se
fossero una sola.

Il **lavoro aritmetico** dell'attenzione densa, cioè il numero di
moltiplicazioni e somme che richiede, contiene per una sequenza di lunghezza $n$
un termine $O(n^2 d)$ per strato, che cresce con il quadrato della lunghezza. Si
tratta di una proprietà dell'operazione stessa, perché le coppie query-chiave
sono $n^2$ e vanno calcolate tutte.

La **memoria intermedia materializzata**, cioè quanti numeri restano scritti
contemporaneamente durante il calcolo, dipende invece dall'implementazione. Una
versione ingenua scrive in memoria l'intera matrice $n \times n$ dei punteggi, e
allora anche lo spazio occupato è quadratico; se invece la matrice non viene mai
scritta tutta insieme, lo spazio non è quadratico.

Il **traffico di memoria**, infine, misura quanti byte si spostano fra la
memoria grande e lenta della scheda grafica e quella piccola e veloce in cui si
eseguono i calcoli. Sulle schede di oggi è spesso il traffico, a parità di
operazioni da compiere, a determinare il tempo di esecuzione.

Tenendo distinte queste grandezze si possono affermare insieme due cose, senza
contraddirsi: [l'attenzione densa calcola un numero quadratico di interazioni,
e un'implementazione esatta può evitare di scrivere in memoria l'intera matrice
quadratica]{.pt-matita}, eseguendo il calcolo molto più in fretta. È la strada
della FlashAttention, che calcola l'attenzione esatta un blocco alla volta: il
risultato è lo stesso e cambia soltanto il modo di eseguirlo, come mostra in
dettaglio la {doc}`sezione sulla FlashAttention </GPU/flash-attention>`. Una
famiglia diversa di rimedi cambia invece quali coppie si calcolano, con finestre
locali o schemi sparsi, e in questo caso l'attenzione non è più densa. Un'altra
ancora riscrive la softmax in modo da non formare mai le coppie, come descrive
il {doc}`capitolo sull'attenzione lineare </AttenzioneLineare/overview>`.

Durante la generazione, quando il modello produce un token alla volta, il
quadro cambia. Con la cache, il lavoro dell'attenzione per ogni token generato
cresce linearmente con la lunghezza del testo già letto, e non con il suo
quadrato; il quadrato ricompare quando si somma su tutti i token generati.
Anche la memoria della cache cresce linearmente con la lunghezza, e resta
occupata per tutta la durata della richiesta: moltiplicata per il numero di
richieste servite insieme, è la prima voce a limitare la lunghezza del contesto
e il numero di conversazioni aperte. La cache, poi, va riletta per intero a
ogni passo, e quando il contesto è lungo è questa lettura a determinare il tempo
per token.

## Gli errori che si fanno davvero

Chi scrive da zero uno strato di attenzione sbaglia più spesso le forme, gli
assi e le convenzioni che la formula stessa. [Molti di questi errori non danno
alcun segnale evidente: il codice gira, le matrici hanno la forma giusta e il
modello impara]{.pt-matita}, soltanto un po’ peggio di quanto potrebbe. L'errore
più facile da diagnosticare è la softmax calcolata sull'asse sbagliato, che
definisce un'altra operazione e ha un sintomo netto: le righe della matrice dei
pesi non sommano più a uno.

```python
import torch

punteggi = torch.tensor([[2., 0., 1.],
                         [0., 3., 1.],
                         [1., 1., 4.]])
print("somma per riga, normalizzando sulle chiavi:",
      torch.softmax(punteggi, dim=-1).sum(dim=-1))
print("somma per riga, normalizzando sulle query: ",
      torch.softmax(punteggi, dim=0).sum(dim=-1).round(decimals=4))
```

```text
somma per riga, normalizzando sulle chiavi: tensor([1.0000, 1.0000, 1.0000])
somma per riga, normalizzando sulle query:  tensor([0.7525, 0.9791, 1.2684])
```

`````{tab} Elementare
Quattro di questi errori riguardano il tabellone, e la {doc}`sezione
sull'attenzione <attenzione>` li ha già mostrati uno per uno. Chi colora per
colonna invece che per riga ottiene righe che non sommano più a uno. Se si
dimentica la divisione prima di colorare, niente si rompe, ma il modello impara
un po’ peggio, tanto più quanto più le liste sono lunghe. Cancellare dopo aver
colorato fa uscire il miscuglio sbiadito. Dare per quadrato il tabellone quando
chi chiede e chi risponde sono due elenchi di parole di lunghezza diversa
allinea il divieto di guardare avanti dalla parte sbagliata.

Il quinto errore è contare i lettori al posto dei taccuini: da quando i lettori
condividono gli appunti i due numeri sono diversi, e una stima fatta sui lettori
sbaglia per eccesso, cioè nella direzione che non fa mai scattare alcun allarme.
Il sesto è consegnare al piano successivo le intensità del colore invece del
miscuglio. Le intensità servono a decidere le proporzioni e, una volta preparato
il miscuglio, il loro compito è finito: al piano successivo va consegnato il
miscuglio delle informazioni, che ha tutt'altra forma e tutt'altro significato.
Il settimo è confrontare due misure di memoria
senza dire che cosa comprendono. I numeri del modello, il tabellone usato
durante il calcolo, i taccuini e tutto ciò che il computer tiene aperto per
lavorare sono voci distinte, e due conti che non dichiarano quali voci
includono non si possono confrontare.
`````

`````{tab} Superiore
**La softmax lungo la dimensione sbagliata.** L'attenzione normalizza sulle
chiavi, separatamente per ogni query, cioè lungo `dim=-1` di un tensore
`(..., L, S)`. Normalizzare lungo le query definisce un'altra operazione, e le
righe di $\mathbf{A}$ non sommano più a 1.

**La scala dimenticata.** Senza il fattore $1/\sqrt{d_k}$ il modello si
addestra lo stesso, ma peggiora al crescere di $d_k$, senza che alcun controllo
lo segnali.

**La maschera applicata dopo la softmax.** Azzerare i pesi vietati dopo la
normalizzazione lascia righe che non sommano a 1; inoltre, se un logit vietato
è abbastanza grande, i pesi delle posizioni permesse finiscono in underflow. Il
divieto va invece sommato ai punteggi prima della normalizzazione.

**La maschera quadrata dove $L \neq S$.** Un triangolo costruito supponendo che
righe e colonne si corrispondano una a una è errato non appena le due lunghezze
differiscono, come accade nella cross-attention e nella decodifica con la
cache. L'allineamento va dichiarato esplicitamente, e deve coincidere con la
convenzione della libreria.

**Le teste di query confuse con quelle di chiave-valore.** In GQA i due numeri
differiscono, e ogni calcolo sulla cache va fatto con $h_{kv}$. Usando $h_q$ si
sovrastima la memoria di un fattore $h_q/h_{kv}$, pari al numero di teste di
query che condividono la stessa testa di chiave-valore. Ad esempio, con
trentadue teste di query e otto di chiave-valore il fattore è quattro, e non
otto come il numero dei gruppi. Poiché la stima è per eccesso, lo sbaglio non
provoca errori di esecuzione immediati.

**I pesi di attenzione scambiati per l'uscita dello strato.** $\mathbf{A}$ è
una matrice intermedia $L \times S$; l'uscita è data da $\mathbf{A}\mathbf{V}$,
a cui seguono la concatenazione delle teste, la proiezione $\mathbf{W}^O$ e il
resto del blocco. Una funzione che restituisce i pesi al posto dell'uscita
produce tensori di forma plausibile e risultati privi di senso.

**La memoria dell'attenzione confrontata senza dichiarare che cosa si conta.**
Pesi, matrice temporanea dei punteggi, cache, attivazioni e memoria sprecata
dall'allocatore sono grandezze distinte, e due misure che non dichiarano quali
voci includono non sono confrontabili.
`````

## Le frasi che si sentono dire

Attorno all'attenzione circolano alcune frasi fatte che resistono perché sono
quasi vere, ma che, esaminate una per una, non reggono.

«L'attenzione è la memoria del modello.» In realtà l'attenzione è
un'operazione di mescolamento, e non conserva niente da una chiamata all'altra.
Durante la generazione l'unica cosa che persiste è la cache, che appartiene al
sistema di inferenza e viene scartata alla fine della risposta. Fra una
conversazione e l'altra il modello non ricorda nulla: ciò che sembra memoria è
testo che qualcuno gli rimette davanti, e la {doc}`sezione sul context
engineering </Agenti/context-engineering>` descrive come lo si sceglie.

«Più teste è meglio.» A $d_{\text{model}}$ fisso, cioè a parità di dimensione
complessiva, aumentare il numero delle teste riduce la dimensione di ciascuna:
con $d_{\text{model}} = 512$, otto teste lavorano in dimensione 64 e trentadue
in dimensione 16. Oltre una certa soglia lo spazio di ciascuna testa diventa
troppo piccolo per rappresentare una compatibilità utile, e la perdita di
risoluzione supera il guadagno in varietà. Il numero di teste va quindi
calibrato sul modello, e non massimizzato. L'articolo del 2017 lo misura a
parità di calcolo (Tabella 3, righe A): con una testa sola il BLEU scende da
25,8 a 24,9, con sedici resta 25,8, con trentadue ridiscende a 25,4. Su un
modello già addestrato, poi, molte teste si possono togliere con perdite
trascurabili {cite}`michel2019sixteen`.

«I pesi di attenzione sono la spiegazione.» È la frase più diffusa e la più
delicata. Quei pesi sono facili da visualizzare, perché sono distribuzioni
sulle posizioni d'ingresso, e la tentazione di leggere un peso alto come «il
modello ha usato questo token perché contava» è forte. Sulla questione si sono
confrontate due posizioni. Jain e Wallace {cite}`jain2019attention` hanno
mostrato casi in cui i pesi appresi sono debolmente legati alle misure di
importanza basate sul gradiente, e casi in cui distribuzioni di attenzione
molto diverse producevano previsioni quasi identiche. Wiegreffe e Pinter
{cite}`wiegreffe2019attention` hanno contestato questo rifiuto categorico,
sostenendo che la risposta dipende da che cosa si intende per spiegazione e da
quali termini di paragone si adottano. La posizione che si può difendere sta
nel mezzo, ed è più ristretta sia della frase fatta sia del suo rifiuto
categorico: [un peso alto indica dove è andata l'aggregazione, ma non dice
perché il modello abbia risposto in quel modo]{.pt-matita}. Per leggere un peso
come una spiegazione servono un metodo e una validazione, di cui si occupa la
{doc}`sezione su attribuzione e interpretabilità meccanicistica
</Interpretabilita/attribuzione-e-meccanicistica>`.

## L'attenzione che si usa davvero

Scrivere l'attenzione a mano serve a capirla, ma chi deve eseguirla in un
modello chiama una funzione di libreria, che sceglie l'implementazione adatta
all'hardware disponibile. In PyTorch questa funzione è
`scaled_dot_product_attention`, e fra i suoi argomenti compaiono quasi tutti gli
oggetti discussi: la maschera, la scala, le teste di chiave-valore.

```{code-block} python
:class: pt-non-eseguibile

import torch.nn.functional as F

# query: (batch, teste_q, L, d_k)    chiave e valore: (batch, teste_kv, S, d_k)
uscita = F.scaled_dot_product_attention(
    query, chiave, valore,
    attn_mask=None,     # maschera booleana o additiva; alternativa a is_causal
    dropout_p=0.0,      # da azzerare in valutazione
    is_causal=True,     # la maschera causale, senza materializzarla
    scale=None,         # None significa 1/sqrt(d_k)
    enable_gqa=True,    # teste_kv < teste_q: la condivisione la fa la funzione
)
```

L'interfaccia nasconde due insidie legate alle convenzioni. La prima riguarda la
maschera booleana: in questa funzione `True` indica che la posizione partecipa
all'attenzione, mentre in `nn.MultiheadAttention`, per `key_padding_mask`,
`True` indica al contrario ciò che va escluso. Scambiare le due convenzioni non
solleva nessun errore, ma porta il modello a guardare le posizioni sbagliate. La
seconda insidia riguarda `is_causal=True`, che non produce la stessa maschera
della funzione `attenzione` scritta a mano. L'argomento allinea la maschera in
alto a sinistra, per cui, con una sola query e un prefisso lungo, quella query
vede soltanto la posizione iniziale; la generazione richiede invece
l'allineamento a destra, che la libreria offre a parte. In decodifica con la
cache, comunque, la maschera non serve, perché con una sola query non c'è niente
da vietare. I vincoli di divisibilità di `enable_gqa`, infine, dipendono dalla
versione e vanno verificati in quella installata.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La stessa formula funziona in due regimi opposti. Quando ha davanti il testo
  già scritto, il modello lavora su tutte le parole insieme; quando scrive, deve
  procedere una parola alla volta, perché la parola successiva non esiste
  ancora.
- Il lavoro svolto su una parola quando la frase finiva lì resta valido quando
  la frase si allunga, perché nessuna parola può guardare avanti. Per questo il
  modello tiene un taccuino che, a differenza di quello della LSTM, non cancella
  mai e si allunga a ogni parola. Nel taccuino si conservano l'etichetta e
  l'informazione di ogni parola, ma non la domanda, che serviva una volta sola.
- Il taccuino evita di ricalcolare, ma non di confrontare: ogni parola nuova
  guarda comunque tutte quelle precedenti, quindi il lavoro per scrivere ogni
  parola cresce insieme al testo.
- Il taccuino occupa molto spazio: per un modello di dimensioni ordinarie,
  mezzo megabyte per ogni parola. Già quattro conversazioni lunghe servite
  insieme occupano più memoria del modello stesso.
- Per ridurre lo spazio sono nate le varianti: far leggere a più lettori lo
  stesso taccuino, tutti insieme (MQA) o a gruppi (GQA), oppure annotare un
  riassunto stenografato da cui etichette e informazioni si ricostruiscono
  (MLA). Nessuna di queste varianti cambia il numero dei lettori: i punti di
  vista restano quanti erano.
- La parola «quadratico» si riferisce a grandezze diverse: quanti calcoli si
  fanno, quanta memoria si occupa durante il calcolo e quanti byte si spostano.
  Confonderle è la fonte di quasi tutti gli equivoci sui costi.
- Gli errori che si commettono costruendo questa macchina riguardano più spesso
  le righe, le colonne e le convenzioni che la formula. Il più delle volte non
  si rompe niente, e il modello impara soltanto un po’ peggio.
- L'attenzione non è la memoria del modello: mescola le informazioni, e non
  conserva niente da una volta all'altra. Fra una conversazione e l'altra il
  modello non ricorda nulla, e la sua apparente memoria è testo che qualcuno gli
  rimette davanti.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Prefisso pieno e decodifica incrementale sono due regimi della stessa
  operazione: nel primo $L = S = T$ e il calcolo è denso e parallelo; nel
  secondo $L = 1$ e $S = T + 1$, e il collo di bottiglia è la banda di memoria.
- Con l'attenzione causale $\mathbf{k}_j$ e $\mathbf{v}_j$ dipendono solo dalle
  posizioni $\le j$, quindi non cambiano quando la sequenza si allunga: è la
  garanzia su cui si fonda la cache. La query $\mathbf{q}_t$ si esaurisce nel
  prodotto e non si conserva, perché nessun passo successivo la usa più. In un
  encoder bidirezionale la garanzia cade dal secondo strato in su; nella
  cross-attention di un encoder-decoder chiavi e valori si calcolano una volta
  sola.
- La cache contiene $2\,n_{\text{strati}}\,h_{kv}\,d_k$ elementi per token, e la
  sua dimensione non dipende da $h_q$. Con trentadue strati, $h_{kv} = 32$ e
  $d_k = 128$ a 16 bit si hanno 512 KiB per token, cioè 4 GiB per una finestra
  di 8192 token.
- MQA porta $h_{kv}$ a 1 e GQA a un valore intermedio, raggruppando le teste di
  query; MLA conserva un latente compresso più una componente di RoPE
  disaccoppiata. Tutte riducono o comprimono le teste di chiave-valore, e
  nessuna modifica $h_q$.
- Con la cache, l'attenzione ha costo $O(t\,d)$ per ogni token generato,
  lineare nella lunghezza del prefisso; il quadrato riappare sommando su tutti i
  token generati. Lavoro aritmetico, memoria intermedia materializzata e
  traffico fra i livelli di memoria sono grandezze distinte, e la parola
  «quadratico», da sola, non dice a quale ci si riferisca.
- Gli errori più frequenti riguardano gli assi e le convenzioni: softmax sulla
  dimensione sbagliata, scala omessa, maschera applicata dopo la
  normalizzazione, maschera causale quadrata con $L \neq S$, $h_q$ usato al
  posto di $h_{kv}$, pesi restituiti al posto di $\mathbf{A}\mathbf{V}$.
- Un peso di attenzione alto indica dove è andata l'aggregazione, ma non spiega
  la risposta del modello: per trattarlo come una spiegazione servono un metodo
  e una validazione. L'attenzione non conserva niente fra una chiamata e
  l'altra; ciò che persiste è la cache, che appartiene al sistema di inferenza e
  viene scartata al termine della risposta.
```
`````

La formula del 2017 è rimasta la stessa; ciò che è cambiato è il modo di
eseguirla, cioè dove si conservano i suoi risultati intermedi, quante teste di
chiave e valore li condividono e in quale ordine si accede ai livelli di
memoria. Le librerie usate negli {doc}`esempi pratici <esempi>` la eseguono
in questo modo.
