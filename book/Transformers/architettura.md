---
titolo_ricerca: "Architettura Transformer: encoder, decoder e posizioni"
descrizione: "Com'è fatto il Transformer del 2017: l'encoder che legge, il
  decoder che scrive, la codifica posizionale e la rete feed-forward di ogni
  blocco."
---
# La struttura del Transformer

Il meccanismo di attenzione è uno dei componenti del Transformer, il modello
descritto nell'articolo del 2017 *Attention Is All You Need*, da cui tutto è
partito. In origine il Transformer è una macchina per tradurre: da un lato
riceve una frase ("The black cat jumps on the wall"), dall'altro restituisce la
traduzione ("Il gatto nero salta sul muro"). Per farlo combina due pile di
blocchi, l’encoder, che legge la frase di partenza, e il decoder, che scrive la
traduzione. A queste si aggiunge un elemento che è facile sottovalutare: un
modo per indicare alla rete *in che ordine* stanno le parole.

```{figure} ../figures/architettura-transformer.svg
:name: fig-blocco-transformer
:alt: "Schema annotato di un blocco Transformer: l'ingresso passa per una normalizzazione, entra nella multi-head attention e si somma alla copia di sé stesso arrivata dalla connessione residua; il risultato passa per una seconda normalizzazione, attraversa la rete feed-forward e si somma di nuovo a sé stesso, prima di uscire verso il blocco successivo."
:width: 62%

Il blocco del Transformer, che si ripete con la stessa struttura in ogni
strato. Contiene due sotto-strati: l'attenzione, in cui le parole si scambiano
informazioni, e la rete feed-forward, in cui ogni parola viene rielaborata
separatamente. Attorno a entrambi stanno la connessione residua e la
normalizzazione descritte nella sezione sull'attenzione, che permettono di
impilare decine di blocchi senza che i primi smettano di imparare. Nel disegno
la normalizzazione si trova all'ingresso di ciascun sotto-strato, come nei
modelli di oggi; nel modello del 2017 si trovava subito dopo la somma.
```

Encoder e decoder sono due pile di blocchi come quello della
{numref}`fig-blocco-transformer`. Nell'encoder il blocco ha due sotto-strati,
la self-attention e la feed-forward; nel decoder ne ha tre, perché fra i due si
aggiunge la cross-attention verso l'encoder. La self-attention del decoder,
inoltre, applica la maschera causale.

All'interno della rete ogni token corrisponde a un vettore $\mathbf{h} \in
\mathbb{R}^{d_{\text{model}}}$, detto la sua *rappresentazione*: il vettore
contiene ciò che il modello ha ricavato della parola fino a quel punto, e non
la parola scritta. Ogni strato, cioè ogni blocco della pila, aggiorna questo
vettore, e il lavoro dell'encoder e del decoder consiste in questa serie di
aggiornamenti successivi.

## L'encoder, la parte che legge

Cominciamo dall'encoder, che è il più semplice dei due. L'encoder trasforma la
frase di partenza in una sequenza di rappresentazioni, una per ogni token, in
cui ciascuna parola porta con sé il contesto in cui compare.

`````{tab} Elementare
L'encoder è una pila di sei piani, costruiti tutti allo stesso modo. Al primo
piano le parole arrivano "grezze", cioè con la rappresentazione che ciascuna ha
fuori da qualunque frase: "nero", ad esempio, è soltanto "nero". A ogni piano,
prima otto lettori rileggono tutta la frase con il meccanismo di attenzione:
ogni parola guarda tutte le altre e si arricchisce delle informazioni che
raccoglie. Poi una piccola rete di neuroni rielabora ogni parola separatamente,
e il risultato sale al piano di sopra. [Piano dopo piano la rappresentazione di
ogni parola si specializza]{.pt-matita}: al sesto piano "nero" è diventato *il
colore di quel gatto in quella frase*. In cima alla pila l'encoder consegna una
versione della frase in cui ogni parola porta con sé il suo contesto.

Perché proprio sei piani, e non quattro? Per la stessa ragione degli otto
lettori della sezione sull'attenzione: è un numero scelto perché nelle prove
dava buoni risultati. I modelli venuti dopo sono arrivati a decine di piani,
oltre cento nei più grandi.
`````

`````{tab} Superiore
L'encoder è una pila di $n_{\text{strati}} = 6$ strati con la stessa struttura e
parametri propri (nel modello base $d_{\text{model}} = 512$). L'articolo del
2017 indica con $N$ il numero di strati; qui non si usa la lettera $N$, che ha
già un altro uso, né la lettera $L$, che indica il numero delle posizioni di
query. Ogni strato contiene due sotto-strati:

1. **Multi-Head Self-Attention**: ogni posizione calcola l'attenzione su tutte
   le posizioni dell'ingresso, e coglie così le relazioni fra coppie di
   posizioni in un solo passo;
2. **Feed-Forward Network (FFN)**: una rete completamente connessa applicata
   *indipendentemente e identicamente* a ogni posizione.

Attorno a ogni sotto-strato ci sono una connessione residua e una layer
normalization, nella forma Post-LN dell'articolo originale,
$\text{LayerNorm}(\mathbf{x} + \text{SubLayer}(\mathbf{x}))$. I modelli
successivi adottano invece la forma Pre-LN della
{numref}`fig-blocco-transformer`, per le ragioni esposte nella {doc}`sezione
sull'attenzione <attenzione>`; le formule che seguono sono quelle del 2017. La
divisione dei ruoli è netta: l'attenzione *mescola* l'informazione fra le
posizioni, la FFN la *trasforma* posizione per posizione. [È l'alternanza delle
due operazioni, ripetuta per $n_{\text{strati}}$ strati, a costruire
rappresentazioni via via più astratte]{.pt-matita}. Per esteso, posto
$\mathbf{H}^{(0)} = \sqrt{d_{\text{model}}}\,\mathbf{X}_{\text{emb}} +
\mathbf{PE}$, lo strato $\ell$ calcola

$$
\begin{aligned}
\mathbf{U}^{(\ell)} &= \text{LayerNorm}\big(\mathbf{H}^{(\ell-1)} +
\text{MultiHead}(\mathbf{H}^{(\ell-1)})\big),\\
\mathbf{H}^{(\ell)} &= \text{LayerNorm}\big(\mathbf{U}^{(\ell)} +
\text{FFN}(\mathbf{U}^{(\ell)})\big).
\end{aligned}
$$

Il fattore $\sqrt{d_{\text{model}}}$ che moltiplica gli embedding viene
dall'articolo, che non ne spiega la ragione. Il suo effetto si può comunque
descrivere: se gli embedding hanno inizialmente varianza $1/d_{\text{model}}$,
il fattore li porta a varianza 1, cioè sulla stessa scala della codifica
posizionale, i cui valori sono compresi fra $-1$ e $1$. Il dropout (con
probabilità $0{,}1$ nel modello base) si applica all'uscita di ogni
sotto-strato, prima della somma e della normalizzazione, e alla somma fra
embedding e codifica posizionale.

Contiamo ora i parametri, esclusi bias e normalizzazioni. Posto
$d = d_{\text{model}}$ e $d_{\text{ff}} = 4d$ come nel modello base, uno strato
di encoder ha $4d^2$ parametri nell'attenzione e $8d^2$ nella FFN, in tutto
$12d^2$; è lo stesso calcolo svolto per GPT-3 nella {doc}`matematica di un
modello linguistico </Matematica/matematica-llm>`. Uno strato di decoder, che
contiene anche la cross-attention, ne ha $16d^2$.
`````

## Il decoder, la parte che scrive

L'encoder restituisce una sequenza di rappresentazioni, non ancora una
traduzione. A produrre la frase d'arrivo, un token alla volta, è il decoder. È
la parte più delicata della macchina, perché mentre scrive non deve vedere le
parole che non ha ancora scritto.

`````{tab} Elementare
Il decoder scrive la traduzione una parola alla volta, e intanto consulta due
fonti: le parole che ha *già scritto*, per non contraddirsi, e il testo che
l'encoder *ha letto*, per restare fedele all'originale. [Deve però rispettare
una regola ferrea, la stessa dei compiti in classe: non si sbircia
avanti]{.pt-matita}.

Per capire a che cosa serve la regola bisogna sapere come si addestra questa
macchina. Le si danno milioni di frasi, ciascuna con accanto la traduzione
giusta scritta da una persona, e la si fa indovinare parola per parola,
controllando ogni volta quanto ci è andata vicina. Durante l'addestramento,
quindi, la macchina ha sotto gli occhi la traduzione giusta, e per questo se ne
copre la parte che non ha ancora prodotto: quando impara a produrre la quarta
parola, ad esempio, può guardare soltanto le prime tre. Se potesse vedere anche
la quarta, "imparerebbe" a copiarla dalla soluzione, e il giorno in cui la
soluzione non c'è (cioè sempre, una volta finito l'addestramento) non saprebbe
fare nulla.

A ogni passo la macchina distribuisce la propria fiducia fra tutte le parole
che conosce, che sono decine di migliaia: un po’ a questa, un po’ a quella. Poi,
fra tutte, sceglie una parola sola. Al passo successivo è questa parola a
rientrare nella macchina, in coda a quelle già scritte, e non l'elenco dei
gradi di fiducia: l'ingresso accetta parole, e un elenco così non ci può
entrare. Durante l'addestramento, però, la parola che rientra è quella vera
della soluzione, e non quella che la macchina avrebbe scelto: così un errore
alla terza parola non le fa sbagliare anche tutto il resto della frase. Le
parole che vengono dopo restano coperte come prima.
`````

`````{tab} Superiore
Anche il decoder ha $n_{\text{strati}} = 6$ strati, ma ciascuno contiene tre
sotto-strati:

1. **Masked Multi-Head Self-Attention**: è la self-attention dell'encoder con
   in più una maschera che esclude le posizioni future. La maschera somma
   $-\infty$ ai loro punteggi prima della softmax, in modo che il loro peso
   sia zero: [la posizione $t$ vede solo $1, \dots, t$]{.pt-matita}. È la
   maschera a rendere il modello autoregressivo, e a far sì che il *meccanismo*
   di condizionamento sia lo stesso in addestramento e in generazione;
2. Cross-Attention: le query vengono dal decoder, chiavi e valori dall'uscita
   dell'encoder; è il sotto-strato con cui la generazione "consulta" la frase
   di partenza;
3. Feed-Forward Network: identica a quella dell'encoder.

Per scrivere le formule indichiamo con $\mathbf{E}$ l'uscita dell'encoder, con
$\text{MultiHead}(\mathbf{Y}; \mathbf{X})$ l'attenzione a più teste che prende
le query da $\mathbf{Y}$ e chiavi e valori da $\mathbf{X}$, e con il pedice
$\mathbf{M}$ la maschera causale. Lo strato $\ell$ del decoder calcola

$$
\begin{aligned}
\mathbf{U}_1^{(\ell)} &= \text{LayerNorm}\big(\mathbf{H}^{(\ell-1)} +
\text{MultiHead}_{\mathbf{M}}(\mathbf{H}^{(\ell-1)}; \mathbf{H}^{(\ell-1)})\big),\\
\mathbf{U}_2^{(\ell)} &= \text{LayerNorm}\big(\mathbf{U}_1^{(\ell)} +
\text{MultiHead}(\mathbf{U}_1^{(\ell)}; \mathbf{E})\big),\\
\mathbf{H}^{(\ell)} &= \text{LayerNorm}\big(\mathbf{U}_2^{(\ell)} +
\text{FFN}(\mathbf{U}_2^{(\ell)})\big),
\end{aligned}
$$

dove chiavi e valori della cross-attention vengono dalla stessa $\mathbf{E}$
in tutti gli strati.

In generazione il decoder produce un token alla volta. All'uscita della pila,
una proiezione lineare sul vocabolario e una softmax danno la distribuzione del
token successivo; nell'articolo la proiezione condivide i pesi con l'embedding
(§3.4). Da questa distribuzione si sceglie un token, e l'ingresso del passo
successivo è l'embedding di quel token, non la distribuzione: un vettore di
$|\mathcal{V}|$ probabilità non può entrare in un ingresso costruito per un
singolo token. Il modo di scegliere il token in generazione (il più probabile,
oppure uno estratto a caso) è una questione a sé, e la {doc}`sezione sui grandi
modelli linguistici <llm>` la tratta a fondo.

In addestramento, invece, entra il token vero, secondo lo schema detto *teacher
forcing*: data una frase di partenza $x_{1:n}$ e una traduzione di riferimento
$y_{1:m}$, si minimizza

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{m} \log p_\theta\big(y_t \mid y_{<t},\,
x_{1:n}\big),
$$

dove i valori $y_{<t}$ sono presi dal riferimento stesso, e la maschera causale
impedisce a ogni posizione di vedere $y_t$ e i token successivi. La maschera
garantisce che il meccanismo sia lo stesso nei due casi, ma i prefissi su cui
il decoder viene interrogato sono diversi: in addestramento sono quelli del
riferimento, in generazione quelli che il decoder ha prodotto da sé. Questa
discrepanza si chiama *exposure bias*, e la {doc}`sezione sulla traduzione con
le reti </NaturalLanguageProcessing/seq2seq-traduzione>` la analizza insieme al
teacher forcing.
`````

```{figure} ../figures/attenzione-mascherata.gif
:name: fig-attenzione-mascherata
:alt: Animazione di una matrice di attenzione 6x6 sulla frase «Il gatto nero salta sul muro». Prima tutte le celle si riempiono di punteggi grigi; poi una scala separa il triangolo superiore, che si spegne perché posto a meno infinito; infine il triangolo inferiore si ricolora con i pesi normalizzati dalla softmax.
:width: 85%

Il divieto di guardare le parole successive, applicato alla matrice dei pesi.
Si chiama *maschera causale*, perché nessuna parola dipende da ciò che viene
dopo: le caselle rivolte al futuro si spengono, e ogni riga ridistribuisce
tutto il suo peso sulle caselle rimaste accese.
```

La {numref}`fig-attenzione-mascherata` mostra la matrice dei pesi del decoder.
Righe e colonne corrispondono alle parole, nell'ordine della frase: ogni riga è
una parola che guarda, ogni colonna una parola guardata, e ogni casella
contiene il peso che la prima assegna alla seconda. Sulla diagonale ogni parola
guarda sé stessa, e queste caselle restano accese. Il triangolo sopra la
diagonale contiene invece le parole che vengono dopo: i loro punteggi sono
portati a $-\infty$ prima della softmax, come nella {doc}`sezione
sull'attenzione <attenzione>`, e per questo i loro pesi risultano esattamente
zero. Ogni riga, di conseguenza, ha somma uno sulle sole posizioni permesse.

## La codifica posizionale: dare un ordine alle parole

La {doc}`sezione sull'attenzione <attenzione>` ha mostrato che l'attenzione, da
sola, non vede l'ordine delle parole: se si rimescola l'ingresso, l'uscita
viene rimescolata allo stesso modo, e nient'altro cambia. Le reti ricorrenti
ricevevano l'ordine dal loro stesso modo di leggere, una parola dopo l'altra.
Il Transformer invece deve aggiungerlo, e lo fa sommando all'embedding di ogni
token un vettore che dipende dalla sua posizione, la **codifica posizionale**
(*positional encoding*). Con questa aggiunta "gatto" in prima posizione e
"gatto" in quinta posizione non sono più la stessa cosa. Resta da decidere in
che modo scrivere la posizione nel vettore.

```{figure} ../figures/positional-encoding.svg
:name: fig-positional-encoding
:alt: "Più onde sinusoidali sovrapposte, di frequenza decrescente: le prime oscillano rapidamente, le ultime lentamente. Letta in verticale a una data posizione, la combinazione dei valori delle diverse onde forma la firma numerica di quella posizione."
:width: 88%

Le frequenze della codifica posizionale. Nessuna onda, da sola, indica in quale
posizione ci si trova: la firma di una posizione è la fila verticale dei valori
che tutte le onde assumono in quel punto (il disegno mostra tre onde, in un
modello vero sono centinaia). Con tre sole onde, tutte di periodo breve, la
fila potrebbe tornare quasi uguale dopo poche decine di posizioni; nel modello
vero l'onda più lenta compie un ciclo in oltre sessantamila posizioni, e due
posizioni non ricevono mai la stessa firma.
```

Come mostra la {numref}`fig-positional-encoding`, la posizione non è scritta
con un semplice contatore (1, 2, 3, …). Il contatore sarebbe la prima idea di
chiunque, ma ha due difetti.

Il primo difetto è che il contatore cresce senza limite. Alla posizione
diecimila verrebbe sommato il numero diecimila, un valore che sovrasta quelli
dell'embedding e che, in generazione, può superare tutti i valori visti in
addestramento. Il secondo difetto compare quando si prova a rimediare al primo.
Se per tenere piccolo il contatore lo si divide per la lunghezza della frase,
il punto a «metà frase» vale 0,5 sia in una frase di sei parole sia in una di
seicento, e lo stesso valore finisce per indicare due posizioni diverse.

Il modello del 2017 soddisfa le due esigenze (valori che restano piccoli e una
firma che non dipende dalla lunghezza della frase) con una famiglia di
sinusoidi. Le sinusoidi sono onde che salgono e scendono fra $-1$ e $1$,
ciascuna con la propria frequenza, cioè con la propria velocità di
oscillazione; le frequenze decrescono in progressione geometrica: ciascuna è
una frazione fissa della precedente.

Poiché ogni coordinata oscilla fra $-1$ e $1$, nessun valore cresce con la
posizione. Ogni onda, poi, si calcola sulla posizione stessa, senza dividerla
per la lunghezza della frase: la stessa posizione riceve quindi la stessa firma
in una frase di sei parole come in una di seicento. Infine, le frequenze
descrivono la posizione su più scale insieme invece che su una sola: [le
frequenze alte distinguono le posizioni vicine, quelle basse indicano in quale
parte della sequenza ci si trova]{.pt-matita}. Con $d_{\text{model}} = 512$ la
sinusoide più lenta ha un periodo di oltre sessantamila posizioni, e nessuna
frase è abbastanza lunga perché la firma si ripeta.

`````{tab} Elementare
A teatro ogni spettatore ha un posto numerato, e la stessa persona seduta in
prima fila o in quinta non sta nello stesso punto della sala. Al Transformer
serve la stessa cosa, un posto numerato per ogni parola, e il modello del 2017
lo scrive con tre orologi affiancati, uno veloce, uno medio e uno lento: il
numero di posto è dato dalle loro lancette. Le lancette non crescono come un
contatore, perché girano e tornano al punto di partenza: in qualunque posizione
della frase, il valore che se ne legge resta sempre nello stesso intervallo. La
lancetta veloce distingue i posti vicini, quella lenta indica in quale parte
della frase ci si trova: il posto si legge così su più scale insieme, invece
che su una sola.

Se si disegna l'altezza della punta di una lancetta mano a mano che l'orologio
avanza, si ottiene un’onda che sale e scende: le tre curve della figura sono
tre lancette che girano a tre velocità diverse. La firma di una posizione è la
fila verticale dei tre punti che le tre onde toccano in quella posizione.

Una lancetta da sola, naturalmente, si ripete: alle tre di notte e alle tre del
pomeriggio la lancetta delle ore sta nello stesso punto. Su un orologio da
parete si ripete anche la posizione di tutte e tre le lancette insieme, ogni
dodici ore, perché le loro velocità sono l'una multipla dell'altra. Le velocità
delle onde, invece, sono molto più distanti fra loro, e la più lenta impiega
oltre sessantamila posizioni a compiere un giro: nessuna frase è abbastanza
lunga perché la fila dei punti torni uguale.

Il posto numerato, dunque, c'è, scritto con le lancette invece che in cifre, e
come a teatro la stessa parola su una poltrona diversa non è più la stessa
cosa: la rete può accorgersi che l'ordine conta. La firma, però, non si
aggiunge in fondo alla lista di numeri della parola, ma si somma, numero per
numero, alla lista che c'è già. Parola e posizione finiscono così mescolate
negli stessi numeri, e la rete deve imparare a distinguerle.

Le lancette hanno anche un vantaggio che il contatore non ha. Spostarsi avanti
di tre parole è sempre la stessa operazione, in qualunque punto della frase:
ogni lancetta ruota di un angolo fisso, grande per la lancetta veloce e
piccolissimo per quella lenta, e quell'angolo dipende soltanto dal tre, non dal
punto di partenza. Chi legge le firme ha quindi un modo di riconoscere «tre
parole più in là» che funziona allo stesso modo all'inizio e alla fine della
frase. Con il contatore diviso per la lunghezza, invece, tre parole più in là
valgono mezza frase se la frase è di sei parole, e mezzo centesimo di frase se
è di seicento.

Nel 2017 le firme erano calcolate a tavolino, con una formula fissata prima di
cominciare: il modello non le imparava, le riceveva già pronte. Non è però
sicuro che il vantaggio delle lancette serva davvero al modello, e a metterlo
in dubbio è un esperimento degli stessi autori: hanno provato a far imparare
le firme al modello, e le traduzioni sono state quasi uguali. I modelli venuti
dopo hanno seguito strade diverse: alcuni fanno imparare le firme, altri
scrivono direttamente quanto sono distanti due parole invece della posizione
di ciascuna. Il posto numerato, in una forma o nell'altra, serve però a tutti.
`````

`````{tab} Superiore
Nell'articolo originale la codifica posizionale è deterministica, ed è formata
da sinusoidi di frequenze diverse:

$$
\text{PE}_{(\text{pos},\, 2i)} = \sin(\text{pos}\;\omega_i)
\qquad
\text{PE}_{(\text{pos},\, 2i+1)} = \cos(\text{pos}\;\omega_i) ,
\qquad
\omega_i = 10000^{-2i/d_{\text{model}}}
$$

dove $\text{pos}$ è la posizione del token, e l'indice $i$ *non* numera le
coordinate, ma le coppie di coordinate, cioè le frequenze: $i$ va da $0$ a
$d_{\text{model}}/2 - 1$, e ogni $i$ riempie le due coordinate $2i$ e $2i+1$
con un seno e un coseno della stessa frequenza $\omega_i$. Su questo punto è
facile sbagliare scrivendo il codice, perché l'articolo scrive «$i$ is the
dimension» e lascia credere che l'indice arrivi a $d_{\text{model}}$.

Ogni posizione riceve così una firma unica, che si somma all'embedding del
token. La scelta delle sinusoidi ha poi una conseguenza: la firma della
posizione $\text{pos} + k$ è una trasformazione lineare di quella di
$\text{pos}$, con una matrice che dipende solo da $k$. Tutto il contenuto della
proprietà sta in quest'ultima condizione. Che due vettori siano legati da
*qualche* matrice è sempre vero, e non dice niente; che la matrice sia la
stessa per ogni $\text{pos}$ è invece ciò che rende rappresentabile la distanza
relativa. La verifica richiede una riga di trigonometria: dalle formule di
addizione,

$$
\begin{pmatrix} \sin((\text{pos}+k)\,\omega_i) \\ \cos((\text{pos}+k)\,\omega_i) \end{pmatrix}
=
\begin{pmatrix} \cos k\omega_i & \sin k\omega_i \\ -\sin k\omega_i & \cos k\omega_i \end{pmatrix}
\begin{pmatrix} \sin(\text{pos}\,\omega_i) \\ \cos(\text{pos}\,\omega_i) \end{pmatrix},
$$

cioè una rotazione di angolo $k\omega_i$ su ciascuna coppia, in una matrice da
cui la posizione $\text{pos}$ è scomparsa. Su questa base gli autori
*ipotizzarono* che la rete potesse rappresentare facilmente le distanze
*relative*. Si tratta però di una congettura, e la loro stessa ablazione la
indebolisce: con codifiche posizionali apprese i risultati sono «quasi
identici» (Tabella 3, riga E, dell'articolo). Molti modelli successivi, infatti,
usano codifiche apprese (come BERT); i modelli linguistici recenti usano quasi
tutti la **RoPE** (*rotary position embedding* {cite}`su2024roformer`), che
costruisce la codifica proprio su quell'identità: ciò che per gli autori del
Transformer era una congettura diventa così un principio di costruzione.

La RoPE non aggiunge niente all'embedding. In ogni strato ruota la query e la
chiave, una coppia di coordinate alla volta, di un angolo proporzionale alla
posizione assoluta del token: $\mathbf{q}_m \mapsto
\mathbf{R}_{m}\,\mathbf{q}_m$ e $\mathbf{k}_n \mapsto
\mathbf{R}_{n}\,\mathbf{k}_n$, dove $m$ e $n$ sono due posizioni, come
nell'articolo della RoPE, e non le lunghezze della traduzione. La matrice
$\mathbf{R}_m =
\operatorname{diag}\big(\mathbf{R}(m\omega_0), \dots,
\mathbf{R}(m\omega_{d_k/2-1})\big)$ è diagonale a blocchi di rotazioni piane $2
\times 2$ e $\omega_i = 10000^{-2i/d_k}$: la stessa legge delle sinusoidi,
calcolata però sulla larghezza $d_k$ di una testa invece che su
$d_{\text{model}}$.

Poiché $\mathbf{R}(\alpha)^\top = \mathbf{R}(-\alpha)$, e due rotazioni nello
stesso piano si compongono sommando gli angoli, nel prodotto scalare le due
rotazioni si riducono a una sola, $\mathbf{R}_m^\top \mathbf{R}_n =
\mathbf{R}_{n-m}$, e il punteggio $\mathbf{q}_m^\top
\mathbf{R}_{n-m}\,\mathbf{k}_n$ dipende dalle posizioni soltanto attraverso la
distanza $n-m$. In altri termini, ogni vettore è ruotato secondo
la posizione assoluta in cui si trova, ma l'attenzione vede soltanto le
posizioni relative.

La stessa idea, cioè scrivere nei punteggi la distanza invece della posizione,
ha altre tre forme. Shaw e colleghi {cite}`shaw2018self` sommano alla chiave un
vettore appreso per ogni distanza $j - i$, troncata oltre una soglia, così che
nei punteggi compaia un termine che dipende dalla query e dalla distanza. T5
{cite}`raffel2020exploring` riduce questo termine a uno scalare per ogni testa
e per ogni fascia di distanza. ALiBi {cite}`press2022train`, infine, non usa
nessuna codifica all'ingresso, e somma ai punteggi una penalità fissa e
lineare, $-\lambda_h\,(i-j)$, con una pendenza $\lambda_h$ diversa per ogni
testa (l'articolo la chiama $m$, ma qui la lettera indica già la posizione
nella RoPE).

Questi schemi differiscono nella capacità di estrapolare. Oltre la lunghezza
vista in addestramento la RoPE incontra angoli mai visti, e le sue prestazioni
peggiorano se non se ne riscalano le posizioni o le frequenze; ALiBi, invece, è
stato costruito per estendersi a contesti più lunghi di quelli di
addestramento.

Il rimedio più semplice per la RoPE è l'interpolazione delle posizioni
{cite}`chen2023extending`. Per allungare il contesto da $n_{\text{add}}$ a $n'$
posizioni si sostituisce la posizione $m$ con $m\,n_{\text{add}}/n'$, così che
gli angoli restino nell'intervallo visto in addestramento, e poi basta una
breve rifinitura dell'addestramento, entro mille passi.

In tutti questi schemi il principio resta lo stesso: l'ordine va introdotto
dall'esterno, perché la self-attention da sola è equivariante rispetto alle
permutazioni (*permutation-equivariant*). Se si permutano i token in ingresso,
le uscite vengono permutate allo stesso modo, e la rappresentazione di ogni
parola non dipende dalla posizione in cui si trova.
`````

## La feed-forward network: il lavoro individuale

Del blocco resta da descrivere un solo componente, quello che nella
{numref}`fig-blocco-transformer` segue l'attenzione. Si chiama **feed-forward
network**, cioè «rete che va in avanti», perché non contiene cicli né ritorni:
i numeri entrano da una parte ed escono dall'altra.

`````{tab} Elementare
Se l'attenzione è una riunione in cui ogni parola ascolta tutte le altre, la
rete feed-forward è il lavoro individuale che segue: la riunione finisce e
ognuno torna alla propria scrivania. Lì rielabora ciò che ha raccolto, in tre
passaggi e con due moduli prestampati, uguali per tutti. Nel primo passaggio
la nota uscita dalla riunione, una lista di 512 numeri, viene ricopiata, con
l'aiuto di un modulo, su un foglio quattro volte più lungo, da 2.048 numeri.
Ognuno di questi numeri è una miscela diversa di quelli di partenza, e mette in
evidenza una combinazione che nella nota corta restava confusa con le altre.

Nel secondo passaggio si rilegge il foglio e si mette a zero ogni numero
negativo. Lo zero resta al suo posto, e il foglio mantiene la stessa
lunghezza. È l'unico momento, alla scrivania, in cui si sceglie invece di
mescolare.

Nel terzo passaggio un secondo modulo riporta il foglio alla lunghezza della
nota di partenza, e di tutto quel materiale tiene soltanto ciò che serve al
piano di sopra. A ogni piano la riunione e il lavoro alla scrivania si
alternano in questo modo.

Ciò che il modello sa è scritto nei numeri stampati sui moduli, cioè nei
parametri: sono i numeri che si contano quando si dice «un modello da sette
miliardi». In un piano dell'encoder, la torre che legge, due terzi di quei
numeri stanno sui moduli della scrivania e un terzo su quelli della riunione.

La riunione usa quattro moduli della stessa grandezza: uno per la query, uno
per la chiave, uno per il valore e uno per rimettere insieme le risposte degli
otto lettori. La scrivania ne usa soltanto due, ma ciascuno è
quattro volte più grande, cioè contiene quattro volte tanti numeri, perché uno
allarga la nota e l'altro la ricomprime: in tutto equivalgono a otto moduli
della prima misura. Il rapporto è otto contro quattro, cioè due terzi
contro un terzo.

Nei piani del decoder, la torre che scrive, le riunioni sono due: quella fra le
parole già scritte e la consultazione dell'altra torre. Lì il rapporto diventa
otto contro otto, e la quota della scrivania scende a metà. I grandi modelli
linguistici di oggi, però, tengono soltanto la torre che scrive e non
consultano nessun'altra torre, per cui la quota torna ai due terzi.

[La parte più semplice della torre contiene anche la maggior parte dei numeri
imparati]{.pt-matita}, e molti ricercatori sono andati a cercare lì il punto in
cui il modello conservi le sue conoscenze.

Così era fatta la scrivania nel 2017, con tre passaggi e due moduli, e i
modelli di oggi l'hanno modificata in due punti. I numeri negativi ora
sbiadiscono invece di sparire di colpo: quanto più sono negativi, tanto più si
avvicinano allo zero. I fogli lunghi, poi, diventano due, compilati con due
moduli diversi: il primo, quello con i negativi sbiaditi, fa da filtro, e
numero per numero decide quanta parte del secondo passa oltre.

Perché il totale dei numeri stampati non cresca, i fogli lunghi si accorciano:
invece di quattro volte la nota di partenza, sono lunghi otto terzi, poco meno
di tre volte. Con il modulo che ricomprime, i moduli di questa misura diventano
tre, ed equivalgono ancora a otto moduli della prima misura. Con gli stessi
numeri da regolare, nelle prove di chi ha introdotto i due fogli il modello
funziona meglio, anche se lui stesso dichiara di non saper spiegare perché.
`````

`````{tab} Superiore
La FFN applica a ogni posizione, indipendentemente e con gli stessi pesi, due
trasformazioni lineari separate da una ReLU:

$$
\text{FFN}(\mathbf{x}) = \max(0,\, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\,
\mathbf{W}_2 + \mathbf{b}_2
$$

Nel modello base la dimensione interna è $d_{\text{ff}} = 2048$, quattro volte
$d_{\text{model}} = 512$: la FFN espande il vettore, applica la non linearità e
lo ricomprime. Il fattore quattro è una scelta degli autori e non deriva da un
argomento teorico. Nella Tabella 3 dell'articolo una FFN più larga migliora i
risultati a parità del resto, pur richiedendo più parametri: con
$d_{\text{ff}} = 4096$ il BLEU sale da 25,8 a 26,2, mentre con
$d_{\text{ff}} = 1024$ scende a 25,4.

[La FFN è la parte concettualmente più semplice, eppure contiene circa due
terzi dei parametri di uno strato di encoder]{.pt-matita}: $2\,d\,d_{\text{ff}}
= 8d^2$, contro i $4d^2$ delle quattro proiezioni dell'attenzione. Negli strati
di decoder, che hanno una seconda attenzione, la quota scende a metà. Nei
grandi modelli linguistici, che sono decoder-only e quindi privi di
cross-attention, la quota della FFN torna a due terzi.

Una linea di ricerca interpreta la FFN come una memoria chiave-valore. Le
colonne di $\mathbf{W}_1$ fanno da chiavi, che si attivano in presenza di
determinate configurazioni dell'ingresso, e le righe corrispondenti di
$\mathbf{W}_2$ fanno da valori, che spostano la previsione del token successivo
{cite}`geva2021transformer`. Si tratta di un'interpretazione sostenuta da
esperimenti, e non di una proprietà dell'architettura.

La FFN con la ReLU è quella dell'articolo originale. I modelli successivi ne
hanno cambiato la non linearità, adottando prima la GELU
{cite}`hendrycks2016gaussian`, una ReLU ammorbidita (in GPT, BERT, GPT-2), e
poi le varianti *gated* proposte da Shazeer {cite}`shazeer2020glu`. Fra queste
c'è **SwiGLU**, che è la scelta prevalente nei modelli recenti:

$$
\text{FFN}_{\text{SwiGLU}}(\mathbf{x}) =
\big(\mathrm{Swish}(\mathbf{x}\mathbf{W}_1) \odot \mathbf{x}\mathbf{W}_3\big)\,
\mathbf{W}_2 ,
\qquad \mathrm{Swish}(z) = z\,\sigma(z).
$$

dove $\mathbf{W}_1, \mathbf{W}_3 \in \mathbb{R}^{d \times d_{\text{ff}}}$ e
$\mathbf{W}_2 \in \mathbb{R}^{d_{\text{ff}} \times d}$, e $\odot$ è il prodotto
elemento per elemento. Nella Swish $z$ è uno scalare, perché la funzione
si applica componente per componente, e $\sigma$ è la sigmoide; ne segue che
$\mathrm{Swish}$ è una ReLU ammorbidita: quasi $z$ per $z$ grande, quasi zero
per $z$ molto negativo. (Shazeer chiama $\mathbf{V}$ la matrice del ramo
lineare; qui quella lettera indica già i valori dell'attenzione, e riusarla
creerebbe confusione.)

Il ramo che contiene la Swish fa da **cancello** (*gate*): con il prodotto
elemento per elemento decide quanta parte di ciascuna unità del ramo lineare
$\mathbf{x}\mathbf{W}_3$ lasciar passare. Le matrici diventano tre invece di
due, e per non aumentare il numero dei parametri si riduce la dimensione
interna da $4d$ a circa $\tfrac{8}{3}d$: così $3 \cdot d \cdot \tfrac{8}{3}d =
8d^2$, quanto $2 \cdot d \cdot 4d$ della versione classica. A parità di
parametri e di passi di addestramento, le prove di Shazeer mostrano una
perplessità inferiore; l'autore dichiara tuttavia di non avere spiegazioni
teoriche per questo risultato.
`````

Con la feed-forward il blocco è completo, e quasi tutti i suoi componenti
esistevano già prima del 2017. L'attenzione con il prodotto scalare si usava
nella traduzione, e la self-attention in lavori sulla lettura e sul riassunto
di testi. La piccola rete applicata a ogni posizione è una rete come quelle del
{doc}`capitolo sulle reti neurali </RetiNeurali/overview>`, e anche la
connessione residua e la normalizzazione erano note. Perfino la codifica
posizionale si usava già, in forma appresa, nelle reti convoluzionali per la
traduzione.

Le novità dell'articolo sono il fattore di scala $1/\sqrt{d_k}$, le teste
multiple e le sinusoidi, ma soprattutto il modo in cui i componenti sono
assemblati: il Transformer è il primo modello di trasduzione fra sequenze
basato sulla sola attenzione, senza ricorrenza né convoluzione
{cite}`vaswani2017attention`. Il blocco si ripete sempre nello stesso ordine,
sei volte nel modello del 2017 e qualche decina di volte in quelli di oggi.

Proprio perché è sempre lo stesso, il blocco ha permesso ai modelli di crescere
di quasi tremila volte, dai 65 milioni di parametri del modello base del 2017
ai 175 miliardi di GPT-3, tre anni dopo. Nel frattempo sono cambiate alcune
scelte (la posizione della normalizzazione, la non linearità della
feed-forward, il modo di scrivere la posizione), ed è cambiata la disposizione
delle pile; il blocco, cioè un'attenzione e una rete per posizione con
connessione residua e normalizzazione attorno, è rimasto lo stesso.

GPT-3 mostra anche che il Transformer non è soltanto una macchina per tradurre.
Questo modello è infatti un Transformer *solo decoder*: conserva la pila che
scrive ed elimina quella che legge, e con essa la cross-attention, per cui i
sotto-strati di ogni blocco passano da tre a due. Il suo compito di
addestramento è prevedere il token successivo: posto davanti a un testo
qualsiasi, il modello lo continua, e continuare un testo che è una domanda
somiglia molto a rispondere. Le famiglie di modelli che nascono da questa
scomposizione sono l'argomento della {doc}`sezione sulle famiglie di modelli
<multimodalita>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il Transformer originale è fatto di due torri: una legge la frase di
  partenza, l'altra scrive la traduzione. Ciascuna ha sei piani, costruiti
  tutti allo stesso modo.
- Ogni piano alterna una riunione e un lavoro individuale. Nella riunione,
  cioè nell'attenzione, ogni parola ascolta tutte le altre, e a condurla sono
  otto lettori in parallelo, ognuno attento a un tipo di legame; nel lavoro
  individuale ogni parola rielabora per conto suo le informazioni raccolte.
  Attorno a entrambi i momenti c'è l'impalcatura che permette di impilare
  molti piani senza che l'addestramento si rompa.
- La torre che scrive rispetta una regola ferrea, non si sbircia avanti:
  mentre produce la quarta parola può guardare soltanto le prime tre. A ogni
  passo consulta anche la frase originale, così come l'ha capita l'altra
  torre.
- L'attenzione, da sola, non sa in che ordine stanno le parole: per questo a
  ciascuna viene sommato prima un posto numerato, cioè la firma della sua
  posizione. Nell'articolo del 2017 la firma è calcolata a tavolino; i modelli
  successivi la costruiscono in altri modi, ma il posto numerato serve a tutti.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il Transformer originale è encoder-decoder: $n_{\text{strati}} = 6$ strati
  per pila, $d_{\text{model}} = 512$, 8 teste di attenzione.
- Ogni strato alterna attenzione (le posizioni si scambiano informazione) e
  FFN (ogni posizione è rielaborata separatamente), con connessione residua e
  layer normalization attorno a ogni sotto-strato.
- Il decoder usa la maschera causale, che vieta a ogni posizione di guardare
  quelle successive, e la cross-attention verso l'encoder.
- L'attenzione ignora l'ordine: la codifica posizionale (sinusoidale
  nell'articolo, appresa o relativa nei modelli successivi) lo reintroduce.
```
`````

Prima di passare alle famiglie di modelli resta da esaminare il costo del
Transformer. Il {doc}`confronto con i modelli precedenti <confronti>` misura
come cresce rispetto a quello delle reti ricorrenti, e la sezione
sull’{doc}`attenzione in pratica <attenzione-in-pratica>` lo valuta mentre il
modello genera, una parola alla volta.
