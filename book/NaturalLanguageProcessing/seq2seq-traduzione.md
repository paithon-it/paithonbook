---
titolo_ricerca: "Seq2seq: tradurre con le reti neurali"
descrizione: "Come una rete traduce una frase: comprimerla in un vettore, la
  nascita dell'attenzione, teacher forcing, beam search e la traduzione neurale
  in produzione."
---
# Da frase a frase: tradurre con le reti

Prova a tradurre in inglese parola per parola la frase «Il gatto nero salta sul
muro»: ottieni *«The cat black jumps on the wall»*, che a un inglese suona
sbagliata, perché nella sua lingua l'aggettivo precede il nome. La traduzione
corretta è *«The black cat jumps on the wall»*: le sei parole italiane sono
diventate sette, e due di esse si sono scambiate di posto. Tradurre, dunque, non
vuol dire sostituire una parola alla volta: vuol dire cogliere il *senso* di una
sequenza di parole e riscriverlo in un'altra sequenza, che può avere una
lunghezza e un ordine diversi.

È questo il compito della traduzione automatica, ed è quello su cui le reti
ricorrenti presentate nella sezione sui {doc}`modelli di sequenza
<modelli-sequenza>` sono state messe alla prova più a fondo.

## Scommettere sulla prossima parola

Prima di tradurre, un modello deve saper *parlare* la lingua d'arrivo, cioè
scrivere frasi corrette in quella lingua. Questa capacità viene dal modello di
linguaggio, già incontrato nella {doc}`sezione sugli *n-gram*
<modelli-ngram>`: un sistema che, data una sequenza di parole, assegna una
probabilità a ciascuna parola che potrebbe seguirla. È ciò che fa la tastiera
del telefono quando, dopo «a domani e buona», suggerisce «serata» e quasi mai
«carburatore». [Rispetto agli *n-gram* cambia chi calcola queste probabilità:
non più una tabella di conteggi, ma una rete ricorrente, con la sua memoria
delle parole precedenti]{.pt-matita}.

`````{tab} Elementare

Se dici ad alta voce «Il gatto nero salta sul…» e chiedi di finire la frase, la
maggior parte delle persone risponde «muro», qualcuno «tetto» o «divano»,
nessuno «marmellata». Un modello di linguaggio fa la stessa scommessa, ma la
esprime con dei numeri: «muro» 35%, «tetto» 25%, «divano» 10%, e così via, fino
a probabilità piccolissime per le parole assurde. Le tre percentuali sono
inventate per mostrare l'idea; in un modello vero le calcola la rete, che ha
imparato a farlo leggendo enormi quantità di testo.

Per giudicare una frase intera si ripete la scommessa una parola alla volta: si
scommette sulla prima parola, poi sulla seconda conoscendo la prima, poi sulla
terza conoscendo le prime due, e così fino alla fine. Tutte queste scommesse,
messe insieme, dicono quanto la frase è plausibile.

Per sapere se il modello scommette bene si usa la stessa pagella degli
*n-gram*, la perplessità, che viene dalla {doc}`teoria dell'informazione
</Matematica/teoria-informazione>`. La perplessità è il numero di facce del dado
che il modello sembra lanciare a ogni parola. Con perplessità 20 il modello è
incerto come chi lancia un dado a 20 facce, con perplessità 5 è quasi sicuro.
Più la perplessità è bassa, meglio è, perché il modello ha ristretto le
alternative. Nei casi estremi, un modello che indovina sempre lancia un dado
con una faccia sola e ha perplessità 1; un modello che sceglie a caso fra le
cinquantamila parole che conosce ha perplessità cinquantamila.

`````

`````{tab} Superiore

Un modello di linguaggio stima la probabilità di un'intera sequenza
scomponendola, con la regola della catena, in un prodotto di predizioni della
parola successiva:

$$
P(w_1, \dots, w_n) = \prod_{t=1}^{n} P(w_t \mid w_1, \dots, w_{t-1}),
$$

dove $w_t$ è la parola al passo $t$. Una RNN calcola ciascun fattore in modo
naturale. Lo stato nascosto $\mathbf{h}_{t-1}$ riassume il prefisso letto fino
a quel punto, e una softmax sul vocabolario ne ricava la distribuzione della
parola successiva,
$P(w_t = v \mid w_{<t}) =
\big[\mathrm{softmax}(\mathbf{W}_{hy}\,\mathbf{h}_{t-1} + \mathbf{b}_y)\big]_v$,
cioè la componente $v$ del vettore prodotto dalla softmax. La rete si addestra
minimizzando la cross-entropia sulla parola successiva, e la sua qualità si
misura con la perplessità per parola, già incontrata nella {doc}`sezione sulla
teoria dell'informazione </Matematica/teoria-informazione>` e usata per
valutare i modelli *n-gram*:

$$
\mathrm{PP} = 2^{H},
\qquad
H = -\frac{1}{n} \sum_{t=1}^{n} \log_2 P(w_t \mid w_{<t}),
$$

dove $H$ è la cross-entropia media sul testo di test. La perplessità si
interpreta come il numero di alternative equiprobabili fra cui il modello
«esita» a ogni passo: un modello perfetto avrebbe $\mathrm{PP}=1$, mentre un
modello che sceglie a caso su un vocabolario di $50\,000$ parole avrebbe
$\mathrm{PP}=50\,000$.

`````

## Leggere in due direzioni

Prima di tradurre una frase bisogna leggerla per intero, e quando la frase è
tutta disponibile la si può leggere nei due versi. Le RNN dei {doc}`modelli di
sequenza <modelli-sequenza>`, invece, leggono soltanto da sinistra a destra,
mentre il senso di una parola dipende anche da ciò che viene *dopo*. Nelle frasi
«La pesca era la sua passione» e «La pesca era matura», ad esempio, nel momento
in cui leggi «pesca» non puoi ancora sapere se si parla di ami o di frutta: lo
scopri soltanto alla fine. Da questa osservazione nasce un'idea degli anni
Novanta, le **RNN bidirezionali** {cite}`schuster1997bidirectional`.

`````{tab} Elementare

Quando rileggi un giallo conoscendo già il colpevole, ogni indizio trova il suo
posto, perché sai come va a finire la storia. Una rete
bidirezionale fa le due letture contemporaneamente. Una cella percorre la frase
da sinistra a destra, un'altra da destra a sinistra, e per ogni parola si
affiancano i due riassunti, quello di ciò che la precede e quello di ciò che la
segue. Questo accorgimento, però, serve soltanto a capire un testo che esiste
già per intero, e non funziona quando si deve generare una frase: mentre
scrivi, le parole successive non esistono ancora, così come nessun autore di
gialli può rileggere il capitolo che deve ancora scrivere. Per questo [chi
*legge* la frase può essere bidirezionale, mentre chi la *scrive* procede
sempre in avanti]{.pt-matita}.

`````

`````{tab} Superiore

Una RNN bidirezionale mantiene due catene di stati indipendenti, una in avanti,
$\overrightarrow{\mathbf{h}}_t = f(\overrightarrow{\mathbf{h}}_{t-1},
\mathbf{x}_t)$, e una all'indietro, $\overleftarrow{\mathbf{h}}_t =
f'(\overleftarrow{\mathbf{h}}_{t+1}, \mathbf{x}_t)$, calcolate da due celle $f$
e $f'$ che non condividono i pesi. La rappresentazione della posizione $t$ è la
loro concatenazione

$$
\mathbf{h}_t = \overrightarrow{\mathbf{h}}_t \oplus \overleftarrow{\mathbf{h}}_t,
$$

che condensa l'intera frase *vista da quella posizione*, con il suo prefisso e
il suo suffisso. Questa architettura è lo standard nei compiti di comprensione
(classificazione, NER, encoding), ma non si può applicare alla generazione
autoregressiva: al passo $t$ la catena all'indietro richiederebbe
$x_{t+1}, \dots, x_n$, che non sono ancora stati generati. [Il decoder resta
quindi unidirezionale per costruzione]{.pt-matita}, e questo vincolo di
causalità ritornerà, sotto forma di *maschera*, anche nei Transformer.
Un'altra scelta, indipendente dalla direzione di lettura, è l’**impilamento**
(*stacked RNN*): più strati ricorrenti sovrapposti, in cui la sequenza degli
stati dello strato $\ell-1$ fa da ingresso allo strato $\ell$, così da ottenere
rappresentazioni via via più astratte.

`````

In PyTorch la lettura nei due sensi si attiva con l'argomento
`bidirectional=True` quando si costruisce la rete. Nella stessa chiamata
compare anche `num_layers=2`, che sovrappone due celle: la seconda non riceve
le parole, ma ciò che ha prodotto la prima. Sono i due modi in cui si può
ingrandire una rete ricorrente: in larghezza (le due direzioni) e in altezza
(gli strati). Tutti e due cambiano le dimensioni di ciò che la rete
restituisce, come mostrano le due forme stampate:

```python
import torch
from torch import nn

lstm = nn.LSTM(
    input_size=64, hidden_size=128,
    num_layers=2,        # due strati impilati
    bidirectional=True,  # lettura in entrambe le direzioni
    batch_first=True,
)

x = torch.randn(1, 6, 64)  # 1 frase, 6 parole ("Il gatto nero salta sul muro")
out, (h, c) = lstm(x)
print(out.shape)  # torch.Size([1, 6, 256]): 2 direzioni x 128 per ogni parola
print(h.shape)    # torch.Size([4, 1, 128]): 2 strati x 2 direzioni
```

```text
torch.Size([1, 6, 256])
torch.Size([4, 1, 128])
```

La prima forma indica che per ciascuna delle sei parole la rete restituisce un
vettore di 256 numeri: i 128 della lettura in avanti affiancati ai 128 di
quella all'indietro. Uno strato lineare posto sopra questa rete deve quindi
ricevere in ingresso 256 numeri, e non 128. La seconda forma indica che gli
stati finali sono quattro, ciascuno di 128 numeri: uno per ogni combinazione di
strato e direzione.

## Comprimere una frase in un vettore

Torniamo alla traduzione. Nel 2014 due gruppi di ricerca arrivano, in modo
indipendente, alla stessa architettura, formata da due reti ricorrenti in serie
e chiamata **encoder–decoder** o **seq2seq**. La prima rete, l’*encoder*
(«codificatore»), legge la frase di partenza $x_1, \dots, x_n$ senza scrivere
nulla, e la riduce a un vettore di dimensione fissa. Questo vettore si chiama
**vettore di contesto** $\mathbf{c}$ (*context vector*) e coincide con l'ultimo
stato nascosto dell'encoder: $\mathbf{c} = \mathbf{h}_n$. La seconda rete, il
*decoder* («decodificatore»), riceve dall'encoder soltanto $\mathbf{c}$, e a
partire da questo genera la frase d'arrivo una parola alla volta.

L'idea di comprimere l'intera frase in un vettore, e di ricavarne la traduzione
con una rete ricorrente, era già stata proposta un anno prima da Nal
Kalchbrenner e Phil Blunsom {cite}`kalchbrenner2013recurrent`, che però usavano
come encoder una rete convoluzionale.

La forma interamente ricorrente arriva nel 2014 con due lavori, che usano
l'architettura in modi diversi. Kyunghyun Cho e colleghi, a Montréal
{cite}`cho2014learning`, nello stesso articolo in cui introducono la GRU, non
usano ancora l'encoder–decoder come traduttore a sé stante: lo impiegano come
ausilio di un traduttore statistico, per assegnare un punteggio alle coppie di
frammenti di frase che quel traduttore conserva in tabella. Ilya Sutskever,
Oriol Vinyals e Quoc Le, a Google {cite}`sutskever2014sequence`, ne fanno
invece un traduttore completo.

Mentre scrive, il decoder predice la parola successiva, come un modello di
linguaggio, con una differenza: la sua predizione non parte dal nulla,
ma dal vettore di contesto. Per questo si dice che il decoder è un modello di
linguaggio **condizionato** dalla frase di partenza: al modello, cioè, è stato
detto di che cosa deve parlare.

```{figure} ../figures/seq2seq-2014.svg
:name: fig-encoder-decoder
:alt: "Schema encoder-decoder: l'encoder legge una a una le tre parole della frase inglese «the cat sleeps» e le comprime in un unico vettore di contesto; da quel vettore il decoder genera la traduzione francese «le chat dort», una parola dopo l'altra."
:width: 100%

Due reti e un vettore in mezzo, su una frase inglese tradotta in francese, il
compito dell'articolo di Google. L'encoder finisce di leggere prima che il
decoder cominci a scrivere: fra i due passa solo quel vettore, e nient'altro.
```

Il «nient'altro» di {numref}`fig-encoder-decoder` è il fatto da cui dipende
tutto il seguito della storia. Il vettore di contesto ha una lunghezza fissata
in anticipo (mille numeri, ad esempio), e [contiene mille numeri sia quando la
frase da tradurre ha cinque parole sia quando ne ha cinquanta]{.pt-matita}: le
frasi lunghe non ricevono spazio in più, anche se ne avrebbero bisogno.

Mentre legge, l'encoder produce dopo ogni parola uno stato nascosto, cioè un
riassunto di ciò che ha letto fino a quel punto: uno dopo «il», uno dopo «il
gatto», uno dopo «il gatto nero», e così via fino alla fine della frase. I
riassunti sono tanti quante le parole, ciascuno con il proprio vettore di
numeri. Al decoder, però, ne viene passato uno solo, l'ultimo: gli altri sono
già stati calcolati, eppure vengono scartati.

`````{tab} Elementare

A un convegno, un interprete ascolta chi parla e ripete in un'altra lingua ciò
che ha detto; di solito, mentre ascolta, prende appunti. Supponi ora di
togliergli il blocco degli appunti: l'interprete ascolta l'intero intervento in
italiano, lo tiene tutto a memoria e soltanto alla fine lo ripete in inglese.
L'encoder corrisponde all'ascolto, il vettore di contesto a ciò che gli resta in
mente, il decoder alla traduzione in inglese.

L'articolo di Google riporta un dettaglio curioso: se all'interprete si faceva
ascoltare la frase al contrario («muro sul salta nero gatto Il»), le traduzioni
miglioravano nettamente.

La ragione è che, in questo modo, l’*inizio* della frase, la prima cosa che
l'interprete dovrà dire, è anche l'ultima che ha ascoltato, ed è il ricordo
più fresco. L'accorgimento rivela così il difetto di fondo: se la qualità
della traduzione dipende da che cosa l'interprete ha ascoltato per ultimo, vuol
dire che una memoria sola ha uno spazio limitato.

Nello stesso anno, a Montréal, un gruppo di ricercatori mise alla prova
interpreti di questo tipo che non usavano l'accorgimento: erano bravi sulle
frasi brevi e sempre più in difficoltà man mano che il discorso si allungava,
perché un solo ricordo non può contenere tutto. L'interprete di Google, che
usava l'accorgimento e aveva un cervello molto grande, reggeva invece anche le
frasi lunghe.

Per affermare che la traduzione «migliorava nettamente» bisogna averla misurata,
e la misura si fa come la correzione di un compito. Si scrive ciò che
l'interprete ha detto accanto alla versione di un traduttore umano, e si
contano le parole che coincidono. Poi si contano le coppie, le terne e le
quaterne di parole consecutive che coincidono, perché sono queste a dire se
anche l'ordine delle parole è giusto.

Un interprete furbo potrebbe ingannare il correttore in due modi, e il
correttore li previene tutti e due. Chi dicesse «il il il il» avrebbe quattro
parole su quattro presenti nella versione del traduttore; per questo ogni
parola conta al massimo tante volte quante compare in quella versione, e le
ripetizioni in più non valgono nulla. Chi dicesse due parole soltanto, scelte
bene, le avrebbe tutte giuste senza aver tradotto; per questo chi produce una
traduzione più corta di quella del traduttore riceve una penalità, tanto più
pesante quanto più la sua traduzione è corta. Questo voto si chiama **BLEU**, ed
è la misura con cui la traduzione automatica si è confrontata per vent'anni.

Nel 2014 le reti di Google (cinque, addestrate separatamente e fatte votare
insieme su ogni traduzione) superano di poco il sistema statistico preso come
termine di paragone, ma restano sotto i sistemi migliori dell'anno. La
traduzione neurale non ha ancora superato quella statistica, ma ha mostrato di
poterlo fare.

Il correttore, però, ha diversi limiti. Anzitutto lavora su un intero gruppo
di frasi e non su una frase sola, perché i voti dei quattro conteggi si
moltiplicano fra loro, e su una frase corta basta una quaterna mancata per
azzerare tutto. Non conosce i
sinonimi: l'interprete che dice «automobile» dove il traduttore ha scritto
«macchina» perde punti pur avendo ragione. Il voto cambia anche secondo il modo
in cui si contano le parole (se «l'uomo» ne fa una o due), quindi due voti si
possono confrontare solo se sono stati dati con le stesse regole e con gli
stessi traduttori di riferimento. E poiché il correttore cerca le parole
dell'interprete nella versione del traduttore, punisce chi inventa una parte
del discorso, mentre chi ne salta un capoverso viene punito poco, e soltanto
dalla penalità sulla lunghezza.

Quando invece all'interprete si chiede un riassunto, l'errore da temere è
proprio saltare delle parti, e il confronto si fa nel verso opposto: si guarda
quante parole del riassunto scritto da una persona compaiono anche in quello
dell'interprete. Questo voto si chiama **ROUGE** {cite}`lin2004rouge`, e da solo
si lascia ingannare dall'altro lato: chi ricopia metà dell'intervento ritrova
quasi tutte quelle parole, e prende il voto massimo. Per questo oggi i due
conteggi, quello che punisce le invenzioni e quello che punisce le omissioni,
si combinano con la media armonica della {doc}`sezione sulle metriche
</MachineLearning/metriche>`, la $F_1$, nella quale un voto basso non può essere
nascosto da un voto alto.

`````

`````{tab} Superiore

Il modello fattorizza la probabilità della frase d'arrivo
$y = (y_1, \dots, y_m)$, data la frase di partenza $x = (x_1, \dots, x_n)$, come

$$
P(y \mid x) = \prod_{i=1}^{m+1} P(y_i \mid y_{<i}, \mathbf{c}),
\qquad
\mathbf{c} = \mathbf{h}_n,
$$

dove $y_{<i} = (y_1, \dots, y_{i-1})$ e $\mathbf{c}$ è il vettore di contesto
(lo stato finale dell'encoder). Il token $y_{m+1} = \texttt{</s>}$ segna la
fine della frase, e fa di $P(\cdot \mid x)$ una distribuzione sulle frasi di
ogni lunghezza. Ogni fattore è calcolato dal decoder, una RNN condizionata da
$\mathbf{c}$ e dotata di una softmax sul vocabolario d'arrivo. Il modo in cui
$\mathbf{c}$ entra nel decoder dipende dall'architettura: in quella di
Sutskever ne è lo stato iniziale, in quella di Cho compare come ingresso a ogni
passo, $\mathbf{s}_i = f(\mathbf{s}_{i-1}, y_{i-1},
\mathbf{c})$.

La qualità delle traduzioni si misura in **BLEU** {cite}`papineni2002bleu`, la
metrica con cui la traduzione automatica si è confrontata per vent'anni, e che
si è provato a usare anche per il {doc}`dialogo <dialogo-chatbot>`. BLEU
confronta la traduzione candidata con uno o più riferimenti umani, contando
quanti $n$-grammi hanno in comune per $n$ da 1 a 4. Il suo funzionamento poggia
su due accorgimenti. Il primo è il **clipping**: un $n$-gramma del candidato
conta al massimo tante volte quante compare nel riferimento, altrimenti «il il
il il» otterrebbe precision $1$. Il secondo è la **brevity penalty**,
$\mathrm{BP} = \min\!\left(1,\, e^{1 - r/c}\right)$, dove $c$ è la lunghezza
totale in token delle traduzioni candidate del corpus e $r$ è la *lunghezza di
riferimento effettiva*, cioè la somma, frase per frase, della lunghezza del
riferimento più vicina a quella del candidato.

La penalità è necessaria perché BLEU è composto di sole precision. Manca un
termine di *recall*, dato che non esiste un modo ovvio di calcolarlo su più
riferimenti insieme; senza correzione, quindi, una traduzione corta, composta
delle sole parole più sicure, avrebbe precision alte senza essere penalizzata
per ciò che omette. Il punteggio è

$$
\mathrm{BLEU} = \mathrm{BP} \cdot
\exp\!\left(\sum_{n=1}^{4} w_n \log p_n\right),
$$

dove $p_n$ è la precision degli $n$-grammi dopo il clipping e $w_n = 1/4$ è il
peso, uniforme, di ciascuno dei quattro ordini.

Per interpretare i punteggi di Sutskever occorre conoscere anche i limiti della
metrica. BLEU è definito sul corpus e non sulla singola frase: le $p_n$ si
accumulano su tutto il test set, mentre su una frase sola basta che nessun
4-gramma coincida ($p_4
= 0$) perché il punteggio vada a zero. Il punteggio dipende inoltre dalla
tokenizzazione e dal numero di riferimenti, al punto che due valori si possono
confrontare solo se ottenuti con un protocollo identico. Per questo esiste
`sacrebleu`: Matt Post misura fino a 1,8 punti di differenza fra configurazioni
d'uso comune, e ne individua la causa principale nella tokenizzazione e nella
normalizzazione applicate ai riferimenti {cite}`post2018call`. Infine, la
metrica non riconosce le parafrasi corrette. Per tutte queste ragioni, una
differenza di un punto non basta, da sola, a stabilire quale di due sistemi sia
migliore.

La metrica complementare, che parte proprio dalla *recall* assente in BLEU, è
**ROUGE** {cite}`lin2004rouge`: il nome, coniato da Chin-Yew Lin, è l'acronimo
di *Recall-Oriented Understudy for Gisting Evaluation*. ROUGE nasce per i
riassunti, dove l'errore che conta è l'omissione. Con un solo riferimento, la
ROUGE-N è la stessa frazione di BLEU con il conteggio del riferimento al
denominatore:

$$
\text{ROUGE-N} = \frac{\sum_{g_n \in R}
\mathrm{Count}_{\text{match}}(g_n)}
{\sum_{g_n \in R} \mathrm{Count}(g_n)} ,
$$

dove $R$ è il riassunto di riferimento, $g_n$ sono i suoi $n$-grammi,
$\mathrm{Count}(g_n)$ è il numero di volte in cui $g_n$ compare in $R$ e
$\mathrm{Count}_{\text{match}}(g_n)$ è il numero di quelle occorrenze che si
ritrovano nel candidato. In altri termini, BLEU conta quanti $n$-grammi del
candidato compaiono nel riferimento, mentre ROUGE conta quanti $n$-grammi del
riferimento compaiono nel candidato.

Questa simmetria si rompe non appena i riferimenti sono più d'uno, che è il caso
normale. BLEU limita il conteggio del candidato al massimo fra i riferimenti. La
ROUGE-N originale, invece, somma numeratore e denominatore su tutti i
riferimenti, e assegna così un peso maggiore agli $n$-grammi condivisi da più
riferimenti. Lo stesso articolo indica anche, per il caso di più riferimenti,
un'altra regola, che prende il massimo delle ROUGE calcolate su ciascuna
coppia di candidato e riferimento. Il pacchetto dell'autore, infine, media
questo massimo con il *jackknifing*, togliendo un riferimento alla volta.

Ad esempio, si considerino il candidato «il gatto dorme» e i due riferimenti
«il gatto dorme» e «il cane». BLEU conta $3$ unigrammi su $3$, ciascuno
limitato alla sua occorrenza massima in un riferimento. La ROUGE-1 originale
somma le coincidenze su entrambi i riferimenti, $3 + 1 =
4$, su $5$ parole di riferimento. Il massimo a coppie vale $1$, e la media del
pacchetto vale $(1 + 1/2)/2 = 0{,}75$. Nessuna delle quattro formule si
ottiene da un'altra scambiando un denominatore.

Accanto alla ROUGE-N si riporta quasi sempre la **ROUGE-L**, che al posto degli
$n$-grammi considera la sottosequenza comune più lunga fra riferimento e
candidato. La metrica ha due proprietà: non richiede che le parole in comune
siano consecutive, quindi tiene conto dell'ordine senza pretendere la
contiguità, e non richiede di fissare $n$ in anticipo. Ha però un difetto: una
sottosequenza comune lunga si ottiene anche allungando il candidato, e per
questo, prima di confrontare riassunti di lunghezza diversa, la si normalizza
sulle lunghezze delle due sequenze. Nel lavoro originale i riassunti erano
tagliati a una lunghezza fissa, e quella normalizzazione era regolata in modo
da contare soltanto la recall.

Per la stessa ragione oggi si riportano quasi sempre le $F_1$, che combinano
precision e recall: una recall pura non diminuisce mai quando il candidato si
allunga, e da sola premia chi ricopia metà dell'articolo.

Sutskever e colleghi usano LSTM a 4 strati con stati di 1000 dimensioni e
ottengono, sul benchmark WMT'14 (il *Workshop on Machine Translation* del 2014)
inglese→francese, un BLEU di $34{,}8$ con un ensemble di cinque modelli, contro
il $33{,}3$ del sistema statistico a frasi preso come riferimento. Quel
$33{,}3$, però, è il sistema di *riferimento* e non lo stato dell'arte, che su
quel compito era $37{,}0$. La rete da sola non lo raggiunge, e vi si avvicina
($36{,}5$) soltanto quando viene usata per riordinare le mille ipotesi prodotte
dal sistema statistico. Nel 2014 la traduzione neurale non ha ancora
superato quella statistica: il sorpasso avviene nel 2016.

Gli autori misurano anche l'effetto dell'inversione dell'ordine delle parole
sorgente: leggere la frase al contrario fa scendere la perplessità di test da
$5{,}8$ a $4{,}7$ e salire il BLEU da $25{,}9$ a $30{,}6$. Dichiarano di non
averne una spiegazione completa, e lo attribuiscono alle molte dipendenze brevi
che l'inversione introduce fra le prime parole di $x$ e le prime di $y$, e che
semplificano l'ottimizzazione.

Il limite strutturale, però, resta: qualunque sia $n$, tutta l'informazione su
$x$ deve passare per un vettore di dimensione fissa. Con un encoder–decoder di
questo tipo la qualità cala rapidamente al crescere della lunghezza della frase,
come misurano nello stesso anno Cho e colleghi {cite}`cho2014properties`, su
modelli addestrati con frasi fino a trenta parole, e come mostra la curva di
RNNencdec nella figura 2 di {cite}`bahdanau2015neural`. Fa eccezione la LSTM
profonda di Sutskever e colleghi, che regge anche sulle frasi lunghe, e gli
autori attribuiscono questa tenuta proprio all'inversione della sorgente.

`````

## Tornare a guardare: la nascita dell'attenzione

La soluzione arriva quasi insieme ai primi modelli seq2seq, nel settembre 2014,
ed è firmata da Dzmitry Bahdanau, Kyunghyun Cho e Yoshua Bengio
{cite}`bahdanau2015neural`. Nasce da una domanda semplice: perché costringere
il decoder a lavorare a memoria, se i riassunti intermedi dell'encoder sono già
disponibili?

L'encoder calcola uno stato $\mathbf{h}_j$ per ogni parola $j$ della frase di
partenza, e il vettore di contesto ne conserva soltanto l'ultimo. L'idea è di
tenerli tutti. Per ogni parola $i$ da produrre, il decoder assegna a ciascuno
stato un peso $\alpha_{ij}$ non negativo, e i pesi hanno somma uno sulle parole
di partenza. Come contesto il decoder usa poi la media pesata degli stati,
$\mathbf{c}_i = \sum_j \alpha_{ij}\,\mathbf{h}_j$. Questo meccanismo si chiama
**attenzione** (*attention*): i pesi indicano quali parole di partenza contano
per la parola che si sta scrivendo, e si ricalcolano da capo per ogni parola
prodotta.

```{figure} ../figures/attention-prima-dei-transformer.svg
:name: fig-allineamento-traduzione
:alt: "Due file di parole, una sopra l'altra: in alto la frase italiana «il gatto nero dorme», in basso la traduzione inglese «the black cat sleeps». Delle linee collegano le parole delle due file, e il loro spessore è il peso dell'attenzione. Le linee spesse legano «il» a «the» e «dorme» a «sleeps» senza incrociarsi, mentre al centro si incrociano: «nero» va a «black» e «gatto» a «cat». Due linee sottili, fra le stesse parole del centro, sono i pesi piccoli rimasti."
:width: 88%

L'allineamento che nessuno ha annotato. Le linee dicono, per ogni parola
prodotta, dove il modello ha guardato: nessuno gliel'ha insegnato, si leggono
a posteriori dai pesi che si è dato da solo.
```

Nella {numref}`fig-allineamento-traduzione` le due linee centrali si
incrociano, e l'incrocio non è un difetto, ma il punto essenziale. In italiano
l'aggettivo segue il nome, in inglese lo precede, e il modello va a
prendere le parole di partenza nell'ordine richiesto dall'inglese, prima la
terza e poi la seconda. Con il vettore unico il decoder non poteva tornare a
prendere le parole: l'ordine si poteva ricostruire soltanto a memoria, perché
la posizione di ciascuna parola si era ormai confusa dentro un unico riassunto,
e su una frase lunga la memoria non basta.

```{figure} ../figures/seq2seq-attenzione.svg
:name: fig-seq2seq-attenzione
:alt: "Encoder-decoder con attenzione: in basso sei stati dell'encoder bidirezionale per «Il gatto nero salta sul muro», in alto il decoder che genera «The black cat»; mentre produce «cat», frecce di spessore diverso collegano ogni parola sorgente al decoder, e la più spessa parte da «gatto»."
:width: 100%

Mentre genera «cat», il decoder (in alto, i suoi stati $\mathbf{s}_1$,
$\mathbf{s}_2$, $\mathbf{s}_3$) consulta *tutti* gli stati dell'encoder
$\mathbf{h}_1, \dots, \mathbf{h}_6$: lo spessore di ogni freccia è il peso di
attenzione, massimo su «gatto», e $\mathbf{c}_3$ è la media pesata degli stati.
```

I pesi della {numref}`fig-seq2seq-attenzione` sono scelti a scopo illustrativo,
e non calcolati da un modello. Mentre produce *«cat»*, il decoder dà il peso
più alto a «gatto» ($0{,}62$), un peso ancora apprezzabile a «nero»
($0{,}20$) e un peso piccolo alle altre parole. Il profilo dei pesi cambia a
ogni passo: quando il decoder produrrà *«wall»*, il peso maggiore andrà su
«muro».

I pesi di attenzione non vanno confusi con i pesi della rete. I pesi della rete
sono le matrici apprese durante l'addestramento, e una volta addestrato il
modello restano fissi; gli $\alpha_{ij}$, invece, si calcolano a partire
dall'ingresso, e cambiano per ogni parola prodotta.

[Con l'attenzione cade il collo di bottiglia del vettore unico]{.pt-matita}:
nessun vettore di lunghezza fissa deve più contenere l'intera frase. Resta
invece intatto il vincolo sequenziale dei {doc}`modelli di sequenza
<modelli-sequenza>`, perché l'elaborazione procede comunque un passo dopo
l'altro. Le strozzature erano dunque due: l'attenzione elimina la prima, e i
Transformer supereranno la seconda.

`````{tab} Elementare

Ridai ora all'interprete il suo blocco, con un appunto per ogni parola
ascoltata. Mentre traduce, non ripete più a memoria: per ogni parola che
pronuncia rilegge tutti gli appunti e dà a ciascuno un voto, alto a quelli che
gli servono in quel momento e basso agli altri. I voti si dividono un totale
fisso, come l'attenzione di una persona: se ne dà di più a un appunto, ne resta
di meno per gli altri. Succede lo stesso quando in classe ascolti il professore
e non senti chi ti parla da dietro. Poi l'interprete mescola gli appunti in
proporzione ai voti, e da questa miscela ricava la parola da dire.

A dare i voti è un piccolo aiutante, che confronta ogni appunto con il punto a
cui è arrivata la traduzione. Nessuno gli ha indicato dove guardare: durante
l'addestramento ha imparato da solo che, quando sta per arrivare *cat*,
conviene dare un voto alto a «gatto». Il metodo ha un costo: per ogni parola
tradotta bisogna votare tutti gli appunti, e più il discorso è lungo, più voti
servono. C'è poi una sorpresa: se si disegna dove cadono i voti, si ottiene
quasi sempre l'allineamento fra le parole delle due lingue («cat» ↔ «gatto»,
«wall» ↔ «muro»), che nessuno aveva chiesto al modello di imparare.
L'allineamento, però, non compare sempre: c'è almeno una coppia di lingue su
cui i voti cadono altrove, e il disegno non somiglia a nessun allineamento.

`````

`````{tab} Superiore

L'encoder produce gli stati $\mathbf{h}_1, \dots, \mathbf{h}_n$ ed è
bidirezionale, così che ogni $\mathbf{h}_j$ rappresenti la parola $j$ con tutto
il suo contesto.
Al passo $i$ il decoder, che si trova nello stato $\mathbf{s}_{i-1}$, calcola un
punteggio di allineamento verso ciascuna posizione sorgente per mezzo di una
piccola rete con un solo strato nascosto:

$$
e_{ij} = \mathbf{v}_a^{\top} \tanh\!\left(\mathbf{W}_a\, \mathbf{s}_{i-1} + \mathbf{U}_a\, \mathbf{h}_j\right),
$$

dove $\mathbf{W}_a$, $\mathbf{U}_a$ e $\mathbf{v}_a$ sono parametri appresi;
questa forma prende il nome di attenzione **additiva**. Una softmax trasforma i
punteggi in pesi, e i pesi definiscono un vettore di contesto *diverso a ogni
passo*:

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{n} \exp(e_{ik})},
\qquad
\mathbf{c}_i = \sum_{j=1}^{n} \alpha_{ij}\, \mathbf{h}_j,
$$

dove $\alpha_{ij}$ misura quanto il passo di decodifica $i$ «guarda» la parola
sorgente $j$ (i pesi sommano a 1), e $\mathbf{c}_i$ è la media pesata degli
stati dell'encoder, che entra nel calcolo di $\mathbf{s}_i$ e della parola
successiva. Il costo è di $n$ punteggi per ciascuno degli $m$ passi di
decodifica, pari a $O(n\,m)$ valutazioni della piccola rete. Quando le due
sequenze hanno lunghezze comparabili ($n \approx m$) il calcolo è quadratico: un
costo che si accetta per superare il collo di bottiglia.

L'anno successivo Luong, Pham e Manning {cite}`luong2015effective` confrontano
forme più economiche del punteggio, calcolate tutte e due con lo stato corrente
$\mathbf{s}_i$ invece che con $\mathbf{s}_{i-1}$. La prima è il prodotto
scalare $e_{ij} =
\mathbf{s}_i^{\top}\mathbf{h}_j$, che richiede che lo stato del decoder e gli
stati dell'encoder abbiano la stessa dimensione (nel loro modello l'encoder
legge in un verso solo). La seconda è la forma bilineare $e_{ij} =
\mathbf{s}_i^{\top}\mathbf{W}_a\mathbf{h}_j$, che non impone questo vincolo e
in cui $\mathbf{W}_a$ è una matrice diversa da quella dell'attenzione additiva.
Queste forme costituiscono l'attenzione *moltiplicativa*, la famiglia da cui
deriverà quella adottata nei Transformer.

Se la si rappresenta graficamente, la matrice dei pesi $\alpha_{ij}$ si legge
di solito come una mappa di allineamento fra le due frasi, appresa senza alcuna
supervisione esplicita. Non sempre, però: confrontando l'attenzione con un
allineatore automatico su sei coppie di lingue, la sovrapposizione sta fra il
$72$ e il $78\%$ in cinque casi e crolla al $15\%$ sul tedesco-inglese, che gli
autori considerano un'anomalia, pur avendo osservato scarti altrettanto grandi
anche con altri dati {cite}`koehn2017six`. Chi ha bisogno dell'allineamento, e
non solo di un'indicazione intuitiva, addestra l'attenzione con l'allineamento
come bersaglio, cioè con la supervisione che qui manca.

`````

È la stessa attenzione che nel {doc}`capitolo sui Transformer
</Transformers/overview>` diventerà l'intera architettura. Vediamola all'opera
su tre soli riassunti, di tre numeri ciascuno:

| riassunto | numeri | peso $\alpha$ |
|---|---|---|
| dopo «il» | `2, 0, 1` | 0,10 |
| dopo «il gatto» | `0, 4, 2` | 0,70 |
| dopo «il gatto nero» | `1, 1, 0` | 0,20 |

I pesi cambiano a ogni passo di decodifica, e li calcola una piccola rete che
confronta ciascun riassunto con lo stato in cui il decoder si trova prima di
scrivere la parola. La rete produce
un punteggio per ogni riassunto, e una softmax trasforma i punteggi in tre
numeri positivi la cui somma è uno: per questo, assegnare più peso a un
riassunto significa toglierne agli altri.

A questo punto i riassunti si mescolano, una componente alla volta. Per la
prima componente: $0{,}10 \times 2 + 0{,}70 \times 0 +
0{,}20 \times 1 = 0{,}4$. Per la seconda: $0{,}10 \times 0 + 0{,}70 \times 4 +
0{,}20 \times 1 = 3{,}0$. Per la terza: $0{,}10 \times 1 + 0{,}70 \times 2 +
0{,}20 \times 0 = 1{,}5$. Il risultato è un nuovo vettore, `0,4 · 3,0 ·
1,5`, che somiglia molto al secondo riassunto e poco agli altri, perché il
secondo riassunto è quello a cui il decoder aveva dato il peso maggiore.

L'operazione che combina più vettori dando a ciascuno un peso si chiama media
pesata, ed è il modo in cui l'attenzione legge gli stati dell'encoder; i pesi,
invece, si calcolano a parte. Il vettore che ne risulta va al decoder, che lo
usa per scrivere la parola successiva: al posto di un vettore di contesto
sempre uguale, il decoder ne riceve uno costruito apposta per il passo che sta
compiendo.

Nei Transformer cambiano due cose. La prima riguarda i punteggi da cui nascono
i pesi. Nel modello di Bahdanau li calcola una piccola rete addestrata insieme
al resto, che riceve un riassunto dell'encoder e lo stato del decoder
(l'attenzione *additiva*); nei Transformer li calcola invece un prodotto
scalare fra due vettori, molto meno costoso (l'attenzione *moltiplicativa*).
La seconda è che scompare la struttura ricorrente: l'attenzione, che qui è un
componente aggiuntivo del decoder, diventa l'intera architettura.

## Addestrare il decoder: teacher forcing ed exposure bias

Il decoder scrive una parola alla volta, e sceglie ciascuna parola guardando
quella che la precede. Durante l'addestramento, però, la parola precedente può
essere di due tipi: quella che il decoder ha appena prodotto, oppure quella che
a quel punto compare nella traduzione di riferimento, e le due possono non
coincidere. La scelta di usare la seconda si chiama **teacher forcing**, alla
lettera «imporre quella del maestro». Durante la generazione, invece, la
traduzione di riferimento non c'è, e il decoder prosegue dalle parole che ha
prodotto, compresi i suoi errori: lo scarto fra le due situazioni si chiama
**exposure bias**.

`````{tab} Elementare

Per insegnarti a tradurre, il professore segue un metodo preciso. Ti dà la
frase italiana e tu scrivi la prima parola inglese; lui la segna se è sbagliata
(è da quel segno che imparerai) e poi, prima di chiederti la seconda, cancella
la tua parola e scrive al suo posto quella giusta. Si procede così fino alla
fine della frase, e scrivi ogni parola partendo da un inizio corretto, anche
quando la tua parola precedente era sbagliata. Il foglio delle soluzioni è la
traduzione umana contenuta nei dati, e il professore è il calcolo che confronta
la tua parola con quella del foglio.

Questa correzione misura anche, in modo esatto, ciò che il professore vuole
sapere davvero: quanto è probabile che tu, lasciato da solo, scriva
l'intera soluzione. Per scriverla tutta devi indovinare la prima parola, poi la
seconda dopo una prima giusta, poi la terza dopo due giuste, e così fino alla
fine. Sono proprio le domande che il professore ti fa, ognuna a partire da un
inizio corretto, e tutte insieme misurano quella probabilità per intero, senza
approssimarla.

Il metodo ha poi un vantaggio pratico. Se la frase ha venti parole, il
professore conosce tutte e venti le domande prima che tu cominci, perché
l'inizio di ciascuna è già scritto sulla soluzione; se invece partisse
dalle tue parole, non potrebbe formulare la settima domanda finché non hai
finito la sesta. Con le domande già pronte una macchina lavora in blocco,
invece di fermarsi venti volte, e anche per questo nessuno rinuncia al metodo.
In una rete ricorrente, dove ogni parola deve comunque attendere il riassunto di
quella precedente, il vantaggio si riduce a un risparmio di lavoro; nei
Transformer, dove quell'attesa scompare, diventa un unico passaggio per
l'intera frase.

Poi arriva il compito in classe, e lì nessuno cancella niente. Scrivi «The», e
poi la seconda parola, partendo dal tuo «The». Se in quel punto la
soluzione aveva «A», stai continuando da un inizio su cui non ti sei mai
esercitato.

Da quel punto in poi la situazione peggiora, ed è questa la parte sorprendente.
Scegli ogni parola successiva guardando una frase già sbagliata, di un tipo che
durante l'esercizio non hai mai visto, e per questo [una parola sbagliata rende
più probabile che sia sbagliata anche la successiva]{.pt-matita}. Lo scarto fra
il modo in cui si impara e il modo in cui si lavora è l'exposure bias, alla
lettera «distorsione da esposizione»: durante l'esercizio si è stati esposti
soltanto ai testi giusti.

I rimedi in uso sono due, e nessuno dei due risolve del tutto il problema. Il
primo rende il metodo meno rigido: ogni tanto il professore lascia la tua parola
invece di correggerla, di rado all'inizio del corso e sempre più spesso man mano
che migliori. In questo modo ti eserciti, ogni tanto, anche a continuare da un
inizio scritto da te.

Il secondo rimedio rinuncia a correggere parola per parola: consegni la
traduzione intera e il professore le dà un voto, con una delle misure
automatiche già viste, BLEU o ROUGE, e con tutti i loro limiti. Il voto arriva
alla fine e non dice quale parola fosse sbagliata, e tu impari per tentativi
da una ricompensa, come nel {doc}`reinforcement learning
</ReinforcementLearning/overview>`, che ha un capitolo proprio. Anche in questo
caso il professore non abbandona del tutto il suo metodo. All'inizio corregge
parola per parola; poi dà un voto soltanto alle ultime parole della frase,
mentre continua a correggere le altre una per una; e la parte votata si allunga
finché non copre l'intera frase.

Il primo rimedio, però, ha un difetto, che si vede guardando che cosa
quell'esercizio premia davvero. La parola che il professore si aspetta è sempre
quella che segue sulla soluzione, qualunque cosa tu abbia scritto subito prima.
Per prendere il voto massimo, allora, non serve nemmeno guardare la tua frase:
basta contare quante parole sono già state scritte e mettere la parola che, in
quella posizione, compare più spesso nelle soluzioni. Ignorare ciò che si sta
scrivendo, però, è proprio ciò che un traduttore non può fare.

Chi ha scoperto questo difetto, però, critica anche il metodo di partenza:
secondo lui, anche correggere parola per parola insegna ad accordarsi con le
soluzioni più che a scrivere frasi verosimili. Restano così due esercizi, e
nessuno dei due è esattamente quello che si vorrebbe.

`````

`````{tab} Superiore

La verosimiglianza di una coppia sorgente-traduzione si fattorizza come

$$
\log P(y \mid x) = \sum_{i=1}^{m+1} \log P(y_i \mid y_{<i},\, x),
\qquad y_{m+1} = \texttt{</s>},
$$

dove $y_{<i}$ sono i token della traduzione di riferimento che precedono la
posizione $i$, e l'ultimo termine è quello del token di fine frase, senza il
quale la somma delle probabilità sulle sequenze di ogni lunghezza non darebbe
uno. Massimizzare questa espressione prescrive di condizionare sul prefisso
vero, e non su quello che il modello produrrebbe: il *teacher forcing* è quindi
la forma esatta della massima verosimiglianza su queste coppie, e non
un'approssimazione adottata per comodità. Il nome si deve a Williams e Zipser
{cite}`williams1989learning`, che lo usano in un contesto diverso, le reti
ricorrenti addestrate in modo continuo, dove la pratica era già in uso.

Da qui discende anche un vantaggio computazionale. Poiché il prefisso vero è
disponibile in anticipo, tutti gli ingressi del decoder sono noti prima di
cominciare, e viene meno la dipendenza dal campionamento: nessun passo deve
attendere che il precedente estragga un token. In una RNN resta la dipendenza
dallo stato, cioè $m$ passi in sequenza, e il vantaggio consiste nel calcolare
tutte le proiezioni ingresso-stato in un unico prodotto di matrici. Nelle
architetture Transformer, invece, dove la causalità è imposta da una maschera e
non da una ricorrenza, cade anche la dipendenza dallo stato, e basta un solo
passaggio in avanti per l'intera frase.

In fase di generazione, però, $y_{<i}$ non esiste, e al suo posto c'è
$\hat{y}_{<i}$, prodotto dal modello stesso. Il modello viene quindi
interrogato su una distribuzione di prefissi che in addestramento non ha mai
visto. Ranzato e colleghi {cite}`ranzato2016sequence` danno un nome allo
scarto: «ci riferiamo a questa discrepanza come *exposure bias*, che si
verifica quando un modello è esposto soltanto alla distribuzione dei dati di
addestramento invece che alle proprie predizioni».

Si tratta dello stesso spostamento di distribuzione che si osserva nella
clonazione comportamentale, trattata per esteso nella {doc}`sezione
sull'apprendimento per imitazione </DeepReinforcementLearning/imitazione>`: il
decoder è una politica che imita le dimostrazioni contenute nei dati, e in fase
di generazione visita stati (i prefissi) che le dimostrazioni non
contengono. Per la clonazione comportamentale Ross e Bagnell stabiliscono il
limite: un modello che sbaglia con probabilità $\epsilon$ per passo sotto la
distribuzione dei dati può accumulare, su un orizzonte di $m$ passi, un costo
$O(\epsilon\,m^2)$ invece dell’$O(\epsilon\,m)$ di un problema supervisionato
ordinario, e il limite è stretto {cite}`ross2010efficient`.

Lo scarto si spiega osservando che la distribuzione condizionata
$P_\theta(y_i \mid y_{<i}, x)$ è stimata con precisione dove i prefissi
abbondano, cioè sul supporto dei dati; fuori dal supporto non c'è alcuna
garanzia, perché i dati non permettono di distinguere fra ipotesi che
coincidono sul supporto e divergono altrove. [Un token deviante porta il modello
in un contesto raro o inedito, dove sbaglia di più]{.pt-matita}, e questo rende
più probabile il token deviante successivo. La popolazione delle sequenze si
sdoppia: quelle ancora sul supporto sbagliano al tasso misurato in
addestramento, quelle che ne sono uscite sbagliano molto di più, e la media fra
le due peggiora finché le proporzioni non si assestano.

I rimedi seguono due strade, e nessuna delle due abbandona il teacher forcing.
Lo *scheduled sampling* di Samy Bengio e colleghi {cite}`bengio2015scheduled`
interpola fra le due situazioni: per ogni token si lancia una moneta, e con
probabilità $1-\epsilon$ si usa $\hat{y}_{i-1}$ al posto di $y_{i-1}$. Il
parametro $\epsilon$, che qui è la probabilità di usare il token vero e non
l'errore per passo di Ross e Bagnell, viene portato da 1 verso 0 nel corso
dell’addestramento (e non lungo la frase), secondo un curriculum.

MIXER, di Ranzato e colleghi, ottimizza la metrica di valutazione con il
gradiente di policy di
{doc}`REINFORCE </DeepReinforcementLearning/policy-gradient>`, ma parte da un
modello già addestrato con la cross-entropia, mantiene le due perdite mescolate
e sposta il confine fra le due una porzione di frase alla volta. Gli autori
sostengono che i due accorgimenti, la perdita mista e lo spostamento graduale
del confine, siano entrambi necessari. Chiamano curriculum anche il proprio
schema, e dichiarano di ispirarsi tanto allo scheduled sampling quanto a DAgger
{cite}`ross2011reduction`, il metodo che
nell'apprendimento per imitazione riconduce il limite a un ordine lineare in
$m$.

Il punto debole sta nel primo rimedio. Huszár {cite}`huszar2015how` mostra che
l'obiettivo dello scheduled sampling è improprio, e che il suo ottimo non
coincide con la distribuzione dei dati nemmeno nel limite di dati e capacità
infiniti: il modello che lo minimizza può ignorare il contenuto del prefisso e
limitarsi a contare le posizioni. La derivazione è svolta su sequenze di
lunghezza due e non viene estesa al caso generale, ma la direzione del risultato
è chiara. Lo stesso lavoro sostiene inoltre che anche la massima verosimiglianza
sia l'obiettivo sbagliato quando lo scopo è generare testo verosimile. Il
contrasto non è fra un rimedio difettoso e un metodo corretto, ma fra
due obiettivi, nessuno dei quali è quello desiderato.

`````

Il danno prodotto dall'exposure bias si può misurare senza addestrare nulla:
basta contare quante parole il modello sbaglia quando riparte ogni volta
dall'inizio giusto, e quante quando continua dalle parole che ha scritto lui.
Per farlo serve una lingua giocattolo di dieci parole, numerate da 0 a 9, in
cui l'unica sequenza valida è quella che conta in avanti: dopo lo 0 viene 1,
dopo il 7 viene 8, dopo il 9 si ricomincia da 0.

Serve poi un modello che, come i decoder veri, guardi due parole per scegliere
la terza, anche se a questa lingua ne basterebbe una. È proprio questo eccesso a
creare coppie di parole che i dati non contengono mai, come «3 7». Sulle coppie
presenti nei dati il modello sbaglia una volta su cento; sulle altre sceglie a
caso fra le dieci parole. Anche su quelle coppie la regola giusta sarebbe la
stessa, ma i dati non permettono di capire quale sia.

Nei dati, dopo «3 4» viene sempre «5», che è al tempo stesso la parola
successiva al 4 e la seconda parola dopo il 3. Le due regole, «la parola dopo
l'ultima» e «la seconda parola dopo la penultima», si separano soltanto su una
coppia come «3 7»: la prima direbbe «8», la seconda «5», e quella coppia nei
dati non c'è. Le ultime due righe stampate sono la controprova: lo stesso
calcolo, ripetuto con un modello che sa continuare anche quelle coppie.

```python
import numpy as np

V, T, N = 10, 60, 20000   # 10 parole, frasi lunghe 60, 20000 frasi per volta
FUGA = 0.01               # sulle coppie che i dati contengono sbaglia 1 su 100

def modello(sa_continuare_fuori):
    """Le probabilità della parola dopo, dato il paio che precede."""
    M = np.full((V, V, V), 1.0 / V)      # coppie mai viste: il modello tira a caso
    for a in range(V):
        coppie = range(V) if sa_continuare_fuori else [(a + 1) % V]
        for b in coppie:
            M[a, b] = FUGA / (V - 1)
            M[a, b, (b + 1) % V] = 1 - FUGA
    return M.cumsum(axis=2)

def scrivi(cum, da_se, seme=20260830):
    """N frasi; se `da_se` è falso, prima di ogni parola torna l'inizio giusto."""
    rng = np.random.default_rng(seme)
    seq = np.zeros((N, T), dtype=int)
    seq[:, 1] = 1
    scritte = np.zeros((N, T), dtype=int)
    for t in range(2, T):
        a, b = (seq[:, t-2], seq[:, t-1]) if da_se else ((t-2) % V, (t-1) % V)
        scelta = (cum[a, b] < rng.random(N)[:, None]).sum(axis=1).clip(0, V - 1)
        scritte[:, t] = scelta
        seq[:, t] = scelta if da_se else t % V
    return seq, scritte

reale = modello(False)
_, con_soluzione = scrivi(reale, da_se=False)
libere, _ = scrivi(reale, da_se=True)
ideali, _ = scrivi(modello(True), da_se=True)
ok_sol = con_soluzione[:, 2:] == np.arange(2, T) % V
ok_lib = libere[:, 2:] == (libere[:, 1:-1] + 1) % V
ok_ide = ideali[:, 2:] == (ideali[:, 1:-1] + 1) % V

print("parola  con la soluzione   da sé   da sé, sulle frasi ancora intatte   frasi intatte")
for t in (0, 8, 28, 57):
    intatte = ok_lib[:, :t].all(axis=1)      # nessun errore prima di questa parola
    print(f"{t+2:6}{100*ok_sol[:, t].mean():16.1f}%{100*ok_lib[:, t].mean():8.1f}%"
          f"{100*ok_lib[intatte, t].mean():36.1f}%{100*intatte.mean():16.1f}%")

print()
print("controprova, con un modello che sappia continuare anche fuori strada:")
print("  da sé      " + "  ".join(f"{100*ok_ide[:, t].mean():.1f}%" for t in (0, 8, 28, 57)))
print("  frasi intatte " + "  ".join(
    f"{100*ok_ide[:, :t].all(axis=1).mean():.1f}%" for t in (0, 8, 28, 57)))
```

```text
parola  con la soluzione   da sé   da sé, sulle frasi ancora intatte   frasi intatte
     2            98.9%    98.9%                                98.9%           100.0%
    10            99.1%    94.2%                                99.1%            92.1%
    30            99.0%    91.2%                                99.0%            75.7%
    59            99.0%    90.9%                                99.0%            56.1%

controprova, con un modello che sappia continuare anche fuori strada:
  da sé      98.9%  99.1%  99.0%  99.0%
  frasi intatte 100.0%  92.1%  75.7%  56.1%
```

La prima colonna è costante: con la soluzione accanto, il modello sbaglia una
parola su cento alla seconda posizione e una su cento alla cinquantanovesima,
perché a ogni passo riparte da un inizio corretto. Nella seconda colonna gli
errori salgono fino a nove su cento, e poi si stabilizzano. La terza spiega da
dove viene questo aumento: fra le frasi che non hanno ancora sbagliato nulla,
il modello continua a sbagliare una volta su cento, esattamente come in
addestramento. Le frasi corrette non peggiorano, ma diventano sempre meno, e la
quarta colonna le conta: da cento su cento scendono a cinquantasei.

La controprova dice quale delle quattro colonne misuri davvero l'exposure bias.
Con un modello che sa continuare anche fuori strada, la seconda colonna resta
al novantanove per cento in ogni posizione, mentre la quarta scende esattamente
come prima, fino a quel cinquantasei. Le frasi si rovinano lo stesso perché
anche questo modello, che fuori strada non peggiora, sbaglia comunque una
parola su cento, e in sessanta parole un errore prima o poi capita. L'exposure
bias, dunque, sta tutto nello scarto fra la prima colonna e la seconda, e le
altre due non ne contengono nulla. Il valore misurato in addestramento è quello
della prima colonna, quello che descrive il modello al lavoro è quello della
seconda, e la differenza fra i due deriva interamente dalle frasi su cui il
modello non si è mai esercitato.

## Generare la frase: greedy e beam search

Resta un problema che finora abbiamo dato per scontato. A ogni passo il decoder
non produce una parola, ma una distribuzione $P(y_i \mid y_{<i}, x)$ su tutto il
vocabolario: decine di migliaia di probabilità la cui somma è uno. Per
ottenere una frase serve una regola di decodifica. La più semplice è la
ricerca **greedy** («avida»), che a ogni passo sceglie la parola più probabile
e, come l'agente avido della {doc}`sezione sui banditi
</ReinforcementLearning/banditi>`, massimizza il guadagno immediato. La parola
migliore *adesso*, però, non porta sempre alla frase migliore *alla fine*.

A indicare al decoder quando fermarsi è un token speciale del vocabolario, il
segnale di fine frase: lo stesso `</s>` incontrato con gli
*n-gram*. Quando il decoder lo sceglie, la traduzione è finita e la generazione
si arresta. Scegliere questo token è una decisione come le altre, e come le
altre può essere sbagliata: se il modello lo produce troppo presto, la frase
resta troncata; se non lo produce mai, il modello continua a scrivere finché
qualcuno non lo interrompe.

`````{tab} Elementare

Con un vocabolario di cinquantamila parole, a ogni passo si aprono cinquantamila
strade, e dopo dieci passi le frasi che si possono comporre sono un numero di
quarantasette cifre: nessun computer potrà mai percorrerle tutte per tenere la
migliore. La frase si costruisce allora un bivio alla volta, e resta da
decidere soltanto quanto guardare avanti prima di scegliere.

Al primo bivio i cartelli che contano sono due: «A» promette 0,50, «The»
promette 0,40, mentre il terzo, «One», si ferma a 0,04 e nessuno lo prende in
considerazione. Chi ha fretta imbocca «A» e non torna più indietro.

Il primo cartello, però, non decide da solo. Una strada vale il prodotto di
tutti i numeri incontrati lungo il cammino, perché sono eventi che devono
verificarsi tutti insieme, come i voti che si moltiplicavano nel filtro
antispam. Al bivio dopo «A», «black» promette 0,30, e la strada «A black» vale
0,50 × 0,30 = 0,15. Al bivio dopo «The», «black» promette 0,60, e la strada «The
black» vale 0,40 × 0,60 = 0,24. [La strada partita in svantaggio si trova ora
in testa]{.pt-matita}.

Per non cadere in questa trappola si mandano avanti più esploratori invece di
uno, e il metodo si chiama **beam search**, «ricerca a fascio». Il numero di
esploratori si decide prima di partire, e si indica con $k$. A ogni bivio gli
esploratori esaminano tutte le strade che si aprono e tengono le $k$ migliori;
le altre si dicono potate, come i rami di un albero. Con $k=2$ restano aperte
sia «A» sia «The»; al bivio successivo si scopre che «The black» è in testa, e
da lì si prosegue fino a «The black cat…».

Il confronto finale, però, ha un difetto, che si vede dai numeri dei cartelli.
Sono tutti minori di uno, quindi ogni moltiplicazione riduce il punteggio: la
strada vincente vale $0{,}40$ al primo bivio, $0{,}24$ al secondo e $0{,}19$ al
terzo. Il punteggio di un cammino lungo scende sempre, anche quando il cammino
sta andando benissimo. Inoltre, alla fine, i cammini da confrontare non hanno
tutti la stessa lunghezza. Un esploratore che imbocca il cartello di fine frase
si ferma lì e viene messo da parte, e il suo punteggio, fatto di due soli
passi, supera quello di chi ha camminato per dieci. Chi confronta i punteggi
così come sono sceglie il cammino più corto, e la traduzione esce troncata a
metà.

Il rimedio è confrontare i cammini con lo stesso metro, tenendo conto della
lunghezza, in modo che a contare sia quanto vale in media un passo e non quanti
passi ci sono. La correzione, però, non si applica per intero: il gruppo di
Google che ha portato la traduzione neurale in produzione era partito proprio
dal valore medio di un passo, e ha trovato che le traduzioni miglioravano
compensando la lunghezza un po’ meno. Ha poi stabilito per tentativi quanto
compensarla. Questa correzione si chiama **penalità di lunghezza**
(*length penalty*), e toglie alle frasi brevi un vantaggio che non meritano.

Resta da decidere quanti esploratori mandare. Con uno solo si torna alla fretta
del primo bivio. Con due, o con dieci, la strada migliore in assoluto può
comunque restare esclusa: se parte da un cartello che sembrava mediocre, viene
abbandonata lì, e nessuno torna indietro a riprenderla. Ogni esploratore in più
richiede di seguire un cammino in più fino alla fine. La sorpresa è che, oltre
un certo numero di esploratori, la traduzione non migliora, ma peggiora.

La ragione è che la penalità di lunghezza attenua il problema delle frasi
corte, ma non lo elimina, perché a preferirle è il modello stesso: più
esploratori si mandano, più è facile che uno di loro trovi una frase corta che
il modello preferisce a tutte le altre. Se si potessero provare davvero tutte
le strade, per molte frasi la traduzione preferita dal modello sarebbe quella
vuota. In traduzione bastano quasi sempre pochi esploratori, al più
qualche decina.

Mandare esploratori alla ricerca della strada migliore ha senso quando esiste
una traduzione giusta da trovare. In una conversazione o in un racconto,
invece, la strada preferita dal modello è spesso la più banale, e allora gli
esploratori restano a casa: la parola si estrae a sorte fra quelle che i
cartelli indicano come buone.

`````

`````{tab} Superiore

Formalmente si cerca $\hat{y} = \arg\max_y P(y \mid x)$, ma le sequenze
possibili sono $|V|^m$ (con vocabolario $V$ e lunghezza $m$): la ricerca
esaustiva è intrattabile, e la scelta greedy ne è soltanto l'approssimazione con
orizzonte 1. La beam search è una via di mezzo: a ogni passo estende le $k$
ipotesi correnti con tutte le parole del vocabolario e ordina le sequenze
ottenute per punteggio cumulato

$$
\mathrm{score}(y_{1:t}) = \sum_{i=1}^{t} \log P(y_i \mid y_{<i}, x)
$$

e conserva le $k$ migliori (con $k=1$ si torna alla greedy). Il costo
computazionale per passo è $k$ volte quello della ricerca greedy, quindi
intermedio fra la scelta greedy e la ricerca esaustiva. La beam search
non è una ricerca esatta: [l'ottimo globale può sfuggire al fascio]{.pt-matita},
e allargare $k$ riduce gli errori di ricerca senza migliorare la traduzione
oltre un certo punto.

Koehn e Knowles rilevano che «in quasi tutti i casi si trovano traduzioni
peggiori oltre un'ampiezza ottima», un'ampiezza che sulle otto coppie di lingue
provate va da $4$ a circa $30$. La causa è che, con un fascio largo, prevalgono
le traduzioni corte {cite}`koehn2017six`. La normalizzazione per lunghezza
attenua il fenomeno senza eliminarlo: l'ampiezza ottima sale fra $30$ e $50$,
ma oltre quel valore la qualità cala ancora. Una ricerca esatta lo
conferma: Stahlberg e Byrne trovano che, per un Transformer base, la traduzione
di punteggio massimo è quella vuota per il $51{,}8\%$ delle frasi del test
WMT'15 inglese→tedesco {cite}`stahlberg2019nmt`. Il difetto sta
nell'obiettivo: la verosimiglianza del modello favorisce sequenze troppo brevi,
e un fascio stretto compensa involontariamente questo errore.

Si noti inoltre che il punteggio, essendo una somma di logaritmi negativi,
penalizza le frasi lunghe, e porterebbe il decoder verso traduzioni troppo
corte. Lo si corregge con una **length penalty** (penalità di lunghezza), ad
esempio dividendo il punteggio per $|y|^{\alpha}$ con $\alpha \approx
0{,}6$–$0{,}7$. Il sistema di traduzione di Google {cite}`wu2016google` parte
proprio da questa euristica, e la sostituisce poi con una variante appena più
elaborata, $lp(y) = \frac{(5+|y|)^{\alpha}}{6^{\alpha}}$, in cui l'esponente
agisce su $(5+|y|)$ e non su $|y|$. Per questo il valore usato dagli autori,
$\alpha = 0{,}2$, non è confrontabile con lo $0{,}6$–$0{,}7$ dell'euristica di
partenza, ed è un dettaglio da tenere a mente prima di citare «l’$\alpha$ di
GNMT». Alla correzione di lunghezza gli autori affiancano poi un secondo
termine, che premia le traduzioni i cui pesi di attenzione hanno coperto tutte
le parole di partenza.

La ricerca del massimo ha senso quando esiste una traduzione giusta a cui
avvicinarsi. Nella generazione aperta (il dialogo, il racconto) è invece la
scelta sbagliata, e ancora una volta a causa del massimo del modello, che lì è
spesso generico o ripetitivo. In quei casi si campiona dalla distribuzione, con
la temperatura e con i tagli top-$k$ e top-$p$ descritti nella {doc}`sezione
sui grandi modelli linguistici </Transformers/llm>`.

`````

```{figure} ../figures/beam-search.svg
:name: fig-beam-search
:alt: "Albero di beam search con larghezza due su tre passi: al primo passo restano nel fascio «A» (0,50) e «The» (0,40); al secondo «The black» (0,24) supera «A black» (0,15); al terzo l'ipotesi migliore è «The black cat» (0,19). I rami scartati sono in grigio tratteggiato."
:width: 100%

Beam search con $k=2$ sull'esempio del testo. Ogni numero è il punteggio della
strada intera fino a lì, cioè il prodotto di tutte le probabilità incontrate
lungo il cammino. La greedy si sarebbe fermata su «A» al primo passo; il
fascio recupera «The black cat».
```

Nella {numref}`fig-beam-search` i rami in terracotta sono le due strade tenute
aperte, quelli grigi tratteggiati sono i rami potati, e il ramo spesso è la
traduzione che la ricerca greedy non avrebbe mai trovato.

## 2016: la traduzione neurale entra in produzione

```{figure} ../figures/traduzione-automatica-da-regole-a-llm.svg
:name: fig-paradigmi-traduzione
:alt: "Linea del tempo con i quattro paradigmi della traduzione automatica: i sistemi a regole scritte da linguisti, i metodi statistici che imparano da testi già tradotti da esseri umani, la traduzione neurale con encoder-decoder e attenzione, e infine i modelli linguistici generalisti che traducono senza essere stati costruiti per farlo."
:width: 100%

Quattro modi di tradurre, in settant'anni. A ogni passaggio si sposta chi
fornisce la conoscenza della lingua: prima il linguista che scrive le regole,
poi una montagna di testi già tradotti da esseri umani (un romanzo e la sua
traduzione, gli atti di un parlamento in due lingue), poi un modello addestrato
apposta, infine un modello che non era stato pensato per questo.
```

L'ultimo passaggio della {numref}`fig-paradigmi-traduzione` è il più singolare,
e lo racconta il {doc}`capitolo sui Transformer </Transformers/overview>`: la
traduzione ha smesso di essere un compito con un'architettura propria ed è
diventata una delle cose che un modello generalista sa fare. Qui interessa
invece la terza tappa, il momento in cui la traduzione neurale entra in
produzione.

Nel settembre 2016 Google annuncia GNMT (*Google Neural Machine Translation*)
{cite}`wu2016google`, un encoder–decoder con attenzione costruito
sull'architettura di Bahdanau, con gli accorgimenti necessari per funzionare su
larga scala. Encoder e decoder sono pile di otto strati LSTM collegati da
connessioni residue, e le parole sono suddivise in unità più piccole, i
*wordpiece*. L'idea dell'impilamento è che il primo strato legge le parole, il
secondo legge ciò che ha prodotto il primo, e così via, ciascuno un po’ più
astratto del precedente.

GNMT sostituisce il sistema statistico su cui si basava Google Translate,
fondato sulla traduzione di frammenti di frase ricavati da grandi raccolte di
testi bilingui. La sostituzione comincia dalla coppia cinese→inglese, che conta
circa 18 milioni di traduzioni al giorno.

Il confronto con il sistema precedente è affidato a valutatori umani, e non a
un punteggio calcolato da un programma (l'articolo riporta anche il BLEU sui
banchi di prova pubblici). Per ogni frase i valutatori danno un voto da 0 a 6 a
tre traduzioni messe una accanto all'altra: quella del sistema statistico,
quella di GNMT e quella di un traduttore umano che conosce bene le due lingue.

A seconda della coppia di lingue, GNMT recupera fra il 58% (inglese→cinese) e
l’87% (inglese→spagnolo) della distanza fra il sistema statistico e il
traduttore umano: della differenza di voto fra i due, cioè, ne colma da poco
più di metà a quasi nove decimi. Gli autori chiamano questa grandezza riduzione
degli errori, e nell'abstract la riassumono in un 60% medio. Si noti che la
misura vale per le frasi su cui è stata fatta: 500 per coppia di lingue,
isolate, prese da Wikipedia e da siti di notizie, e definite semplici dagli
autori stessi.

[Da quel momento le reti ricorrenti che abbiamo studiato traducono ogni giorno
per un servizio di massa]{.pt-matita}, e quello di Google non è l'unico caso:
negli stessi mesi entrano in produzione altri sistemi neurali
{cite}`koehn2017six`.

Pochi mesi dopo, invece di un modello per ogni coppia di lingue, lo stesso
gruppo ne addestra uno solo su tutte le coppie insieme, e scopre che il modello
traduce anche fra due lingue che non ha mai visto in coppia
{cite}`johnson2017google`. È un indizio che dentro una rete addestrata su molte
lingue si formi qualcosa di simile a una lingua franca interna. Questo sviluppo
è ripreso nella {doc}`sezione sui modelli multilingue
</Transformers/multilingua>`.

Il passo successivo arriva nel 2017 {cite}`vaswani2017attention`, e nasce da
un'osservazione: se l'attenzione collega direttamente ogni parola generata a
tutte le parole di partenza, lo stato che scorre passo dopo passo non serve
più, e una rete fatta di sola attenzione si può addestrare in parallelo
sull'intera frase. È l'architettura descritta nel {doc}`capitolo sui
Transformer </Transformers/overview>`.

Prima di arrivarci restano tre compiti in cui la frase non viene tradotta in
un'altra lingua: assegnare un'etichetta a ogni parola ({doc}`etichettatura di
sequenze <etichettare-sequenze>`), ricostruire la struttura della frase
({doc}`sintassi e parsing <struttura-frase>`) e sostenere una conversazione
({doc}`dialogo e chatbot <dialogo-chatbot>`).

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello di linguaggio scommette sulla parola successiva, e la sua pagella
  è la perplessità: il numero di facce del dado con cui sembra scegliere a
  ogni passo. Più è bassa, più il modello ha ristretto le alternative.
- Le RNN bidirezionali leggono la frase nei due sensi contemporaneamente, come
  chi rilegge un giallo conoscendo già il colpevole. Sono preziose per *capire*
  un testo che esiste già per intero, ma inutilizzabili per *scriverne* uno,
  perché mentre si scrive le parole successive non esistono ancora.
- Seq2seq è l'interprete senza appunti: una rete, l'encoder, ascolta l'intera
  frase di partenza e la conserva in un unico ricordo; una seconda rete, il
  decoder, la ripete nell'altra lingua partendo da quel ricordo. Se la frase è
  lunga, il ricordo non riesce a contenerla tutta: è il collo di bottiglia.
- L’attenzione di Bahdanau restituisce all'interprete i suoi appunti, uno per
  ogni parola ascoltata. Per ogni parola che pronuncia, l'interprete dà a
  ciascun appunto un voto, e i voti si dividono un totale fisso; poi mescola gli
  appunti in proporzione ai voti. Nessuno gli ha insegnato dove guardare, eppure
  dai voti si ricava quasi sempre l'allineamento fra le parole delle due lingue
  (quasi: su qualche coppia di lingue i voti cadono altrove). È la stessa idea
  che nei Transformer diventerà centrale.
- Mentre impara, il decoder riparte dopo ogni parola da quella giusta invece
  che dalla propria (*teacher forcing*); per questo tutte le domande della
  frase sono note in anticipo, e si risparmia molto lavoro. Quando poi lavora
  da solo, quella correzione non c'è, e da un inizio sbagliato deve continuare
  in un modo in cui non si è mai esercitato. Nella lingua giocattolo di dieci
  parole sbaglia nove parole su cento, mentre in addestramento ne sbagliava una,
  e tutto il danno sta in questo scarto. Le frasi ancora senza errori continuano
  a sbagliarne una su cento: quel nove è la media fra queste frasi e quelle già
  uscite di strada. Si rimedia lasciandogli ogni tanto la propria parola già
  durante l'addestramento, oppure dandogli un voto sulla traduzione intera. Il
  primo rimedio, però, si può aggirare: l'esercizio si vince ignorando ciò che
  si è appena scritto, che è proprio ciò che un traduttore non può fare.
- Scegliere ogni volta la parola più probabile è miope, perché la strada che
  parte peggio può risultare la migliore alla fine. La beam search tiene aperte
  le poche strade più promettenti e decide qualche passo più avanti, con una
  correzione per la lunghezza che attenua, senza eliminarla, la preferenza del
  modello per le frasi corte. Per questo, oltre un certo numero, più esploratori
  danno traduzioni peggiori.
- Un testo generato si giudica confrontandolo con quello scritto da una
  persona, e il verso del confronto dipende dall'errore che si vuole evitare. In
  traduzione l'errore grave è inventare, e si guarda quante parole della
  macchina compaiono nella versione umana (BLEU); in un riassunto l'errore grave
  è saltare, e si guarda quante parole della versione umana compaiono in quella
  della macchina (ROUGE). Per interpretare un punteggio bisogna sapere in
  che verso è stato calcolato.
- Nel 2016 la traduzione neurale entra in produzione con GNMT di Google; nel
  2017 il Transformer abbandona la lettura passo dopo passo e conserva soltanto
  l'attenzione.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un modello di linguaggio assegna una probabilità alla parola successiva; la
  sua qualità si misura con la perplessità $2^H$: il numero di alternative
  equiprobabili fra cui esita a ogni passo.
- Le RNN bidirezionali leggono la frase nei due sensi: sono preziose per
  *capire*, ma inutilizzabili per *generare*, perché le parole future non
  esistono ancora; per questo il decoder è unidirezionale per costruzione.
- Nel seq2seq un encoder comprime la frase sorgente in un vettore di contesto,
  e un decoder la riscrive nell'altra lingua. Il vettore di dimensione fissa è
  un collo di bottiglia: la qualità dell'encoder–decoder di base cala con la
  lunghezza della frase (fa eccezione la LSTM profonda di Sutskever, con la
  sorgente invertita).
- L’attenzione di Bahdanau elimina il collo di bottiglia: a ogni passo il
  decoder consulta *tutti* gli stati dell'encoder, con pesi $\alpha_{ij}$
  ricalcolati dall'ingresso (appresi sono i parametri che li producono). La
  *scaled dot-product attention* dei Transformer discende dalla forma
  moltiplicativa di Luong.
- L'addestramento condiziona sul prefisso di riferimento $y_{<i}$ (teacher
  forcing). È la forma esatta della massima verosimiglianza sulle coppie, token
  di fine frase compreso, e rende noti in anticipo gli ingressi del decoder: su
  una RNN restano comunque $m$ passi in sequenza, mentre con una maschera
  causale il passaggio diventa uno solo. In generazione il condizionamento è
  invece su $\hat{y}_{<i}$, cioè su prefissi fuori dal supporto dei dati: è
  l’exposure bias {cite}`ranzato2016sequence`, lo stesso spostamento di
  distribuzione della clonazione comportamentale. Si misura come scarto fra
  l'errore per token con il prefisso vero e quello con il prefisso proprio, e
  non sulla quota di sequenze intatte, che scende allo stesso modo anche senza
  exposure bias. I rimedi sono lo *scheduled sampling*
  {cite}`bengio2015scheduled`, il cui obiettivo è però improprio e il cui
  stimatore è inconsistente {cite}`huszar2015how`, e MIXER, che mescola
  cross-entropia e gradiente di policy invece di sostituire la prima con il
  secondo.
- In generazione la scelta greedy è miope; la beam search tiene aperte le $k$
  ipotesi migliori, con una *length penalty* che evita di penalizzare le frasi
  lunghe. Allargare il fascio riduce gli errori di ricerca, ma oltre
  un'ampiezza ottima la traduzione peggiora, perché il massimo del modello
  favorisce le traduzioni troppo corte {cite}`koehn2017six`, fino a quella
  vuota {cite}`stahlberg2019nmt`. Nella generazione aperta il massimo è
  generico, e si campiona dalla distribuzione.
- BLEU {cite}`papineni2002bleu` è una precision di $n$-grammi con *clipping*,
  corretta dalla *brevity penalty*; è definito sul corpus, dipende dal
  protocollo e non riconosce le parafrasi. Nel 2014 la rete da sola ($34{,}8$)
  supera il sistema statistico di riferimento ($33{,}3$), ma non lo stato
  dell'arte ($37{,}0$).
- La metrica corrispondente per i riassunti è ROUGE {cite}`lin2004rouge`, una
  recall sugli $n$-grammi del riferimento, perché nei riassunti l'errore grave è
  l'omissione. Con un solo riferimento è la frazione di BLEU con il
  denominatore scambiato; con più riferimenti non lo è più, perché BLEU limita
  il conteggio al massimo, mentre la ROUGE-N originale somma. La ROUGE-L usa la
  sottosequenza comune più lunga, che tiene conto dell'ordine senza pretendere
  la contiguità e non richiede di fissare $n$; si riportano le $F_1$ perché una
  recall pura premia il candidato lungo.
- Nel 2016 la traduzione neurale entra in produzione con GNMT (con una
  valutazione umana su frasi semplici e isolate); nel 2017 il Transformer
  elimina la ricorrenza.
```
`````
