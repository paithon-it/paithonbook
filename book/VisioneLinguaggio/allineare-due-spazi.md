---
titolo_ricerca: "CLIP: un solo spazio per immagini e parole"
descrizione: "Come addestrare un modello su coppie di immagini e didascalie
  perché finiscano nello stesso spazio: la loss simmetrica, la temperatura e il
  batch."
---
# Un solo spazio per le immagini e le parole

Le mille categorie di ImageNet, il dataset su cui è stata addestrata buona
parte dei modelli della visione artificiale, comprendono circa centoventi razze
di cane e nessuna classe «persona»: ci sono uno «sposo», un «giocatore di
baseball» e un «sommozzatore», ma l'essere umano in quanto tale non è una
categoria.

L'assenza dipende dal modo in cui si costruisce un classificatore. Qualcuno
stabilisce un elenco di classi, qualcun altro etichetta milioni di immagini
secondo quell'elenco, e il modello impara a rispondere sempre alla stessa
domanda: a quale delle mille classi appartiene l'immagine. Per il modello, ciò
che non sta nell'elenco non esiste, che sia una radiografia o una fattura; e
la descrizione «un gatto nero che salta sul muro» non si può nemmeno porre
come domanda, perché è una frase e non una classe.

La soluzione abituale è il transfer learning, descritto nella
{doc}`sezione sulla classificazione
</VisioneArtificiale/classificazione-transfer>`. Si prende una rete
pre-addestrata, se ne toglie la testa (l'ultimo strato, quello che sceglie fra
le classi), al suo posto se ne mette una nuova con tante uscite quante sono le
classi del problema, e la si addestra su esempi etichettati a mano. Il metodo
funziona, ed è ancora il modo normale di costruire un classificatore quando le
classi sono poche e non cambiano. Ogni volta che l'elenco cambia, però, bisogna
ricominciare: una classe in più richiede immagini nuove, etichette nuove, un
nuovo addestramento e un nuovo modello da mettere in servizio. In altri
termini, [le risposte che il sistema può dare sono stabilite una volta per
tutte, prima di cominciare]{.pt-matita}.

È possibile, allora, costruire un modello a cui indicare le classi a
parole, nel momento in cui servono? Per arrivarci bisogna cambiare la domanda
che si fa al modello.

## Non «che cosa è», ma «quale di queste»

Per cambiare la domanda serve lo spazio degli embedding, già incontrato per le
parole: uno spazio vettoriale in cui *gatto* finisce vicino a *felino*, e in
cui la vicinanza fra due vettori si misura con la similarità del coseno. La
similarità del coseno è un numero compreso fra $-1$ e $+1$, tanto più alto
quanto più i due vettori puntano nella stessa direzione.

Per classificare immagini, lo spazio deve contenere anche le fotografie, oltre
alle parole. La foto di un gatto nero su un muro, ad esempio, deve avere un
coseno più alto con la frase «un gatto nero su un muro» che con la frase «una
scodella di minestra». Non serve che i due vettori coincidano: la distanza che
resta fra le foto e le frasi prende il nome di *modality gap*, ed è
l'argomento del paragrafo «Modality gap: un solo spazio, due quartieri».

L'idea, resa celebre da CLIP {cite}`radford2021learning` nel 2021, consiste
nell’[addestrare due reti separate, un encoder di immagini e un encoder di
testo, a portare le loro uscite nello stesso spazio vettoriale]{.pt-matita}.
Il metodo ha dei precedenti, che l'articolo stesso indica come antenati della
sua loss: la *multi-class N-pair loss* di Sohn, la InfoNCE e ConVIRT, che aveva
già adattato una loss di questo tipo a radiografie e referti medici.

Il compito su cui le due reti si addestrano è l’**appaiamento**: dato un batch
di $B$ immagini insieme alle loro $B$ didascalie, presentate in ordine
mescolato, il modello deve ritrovare per ciascuna immagine la didascalia che le
appartiene.

```{figure} ../figures/clip-testo-e-immagini.svg
:name: fig-clip-matrice
:alt: "Un gruppo di immagini passa nell'encoder visivo e un gruppo di didascalie nell'encoder testuale; i due insiemi di vettori vengono confrontati a due a due in una matrice di similarità. Le celle sulla diagonale, che corrispondono agli abbinamenti corretti, vanno massimizzate; tutte le altre, gli abbinamenti sbagliati, vanno minimizzate."
:width: 96%

La matrice di similarità rappresenta il compito. Ogni riga contiene una
risposta giusta e molte sbagliate, e sono queste ultime, numerose e ottenute
senza alcuna etichettatura, a dare il contributo maggiore all'addestramento.
```

`````{tab} Elementare

Su un tavolo ci sono quattro fotografie e, in disordine, quattro didascalie
ritagliate dal giornale. Nessuno ti dice che cosa raffigurano le foto: ti si
chiede soltanto di appaiarle, cioè di mettere ogni foto accanto alla sua
didascalia. Questo gioco sembra chiedere meno di «riconosci il soggetto», ma in
realtà chiede la stessa cosa in modo indiretto. Per appaiare bene, infatti,
devi comunque aver capito che nella prima foto c'è un gatto su un muro, e che
una delle didascalie parla di un gatto su un muro.

Il vantaggio di questo gioco è che nessuno deve preparare le risposte, perché
le didascalie esistono già. Ogni immagine pubblicata sul web è accompagnata da
un testo: la frase sotto la foto, la descrizione alternativa che serve a chi
non vede, il nome del prodotto in un catalogo.

Immagini e testi formano così coppie già appaiate, e se ne trovano a milioni:
per addestrare CLIP ne sono state raccolte quattrocento milioni. Nessuno le ha
etichettate, e nessuno ha stabilito un elenco di classi da riconoscere. Per
raccoglierle, gli autori hanno cercato sul web le coppie in cui compariva una
fra mezzo milione di parole e frasi diverse, e ne hanno tenute al più ventimila
per ciascuna, perché non ci fossero, ad esempio, mille foto di gatti per ogni
foto di tram. Si tratta comunque di una supervisione, ma di una supervisione
naturale: nasce dal fatto che le persone, quando pubblicano un'immagine,
scrivono accanto che cosa c'è.

`````

`````{tab} Superiore

Formalmente si apprendono due funzioni, $f_{\text{img}}$ e $f_{\text{txt}}$,
che portano rispettivamente un'immagine e una sequenza di token in un unico
spazio di rappresentazione $\mathbb{R}^d$; in CLIP l'ultimo passo di ciascun
encoder è una proiezione lineare in quello spazio. L'encoder visivo è una CNN
o un Vision Transformer {cite}`dosovitskiy2021image`; quello testuale è un
Transformer con maschera causale, di cui si prende la rappresentazione
dell'ultimo token. Le due uscite si normalizzano:

$$
\mathbf{I}_i = \frac{f_{\text{img}}(\tilde{\mathbf{I}}_i)}{\lVert f_{\text{img}}(\tilde{\mathbf{I}}_i) \rVert_2},
\qquad
\mathbf{T}_j = \frac{f_{\text{txt}}(\tilde{\mathbf{T}}_j)}{\lVert f_{\text{txt}}(\tilde{\mathbf{T}}_j) \rVert_2},
$$

dove $\tilde{\mathbf{I}}_i$ è l'immagine $i$-esima del batch (il tensore
di pixel che nella {doc}`pagina di apertura </VisioneLinguaggio/overview>` era
indicato con $\mathbf{I}$); $\tilde{\mathbf{T}}_j$ è la sequenza di token della
didascalia $j$-esima; $\mathbf{I}_i, \mathbf{T}_j \in \mathbb{R}^d$ sono i due
embedding.

Si noti che la notazione $\mathbf{I}_i$, $\mathbf{T}_j$ è quella della Figura 1
dell'articolo su CLIP, dove i due simboli indicano gli embedding normalizzati e
non i dati grezzi; lo pseudocodice della Figura 3 li chiama invece $I_e$ e
$T_e$, e riserva $I$ e $T$ ai dati. Qui $\mathbf{I}_i$ è un vettore e
non un reticolo di pixel, benché il maiuscolo grassetto indichi di solito una
matrice: il maiuscolo viene dall'articolo, mentre il grassetto conserva il suo
significato e indica che l'oggetto ha più di una componente. Il $T$ in tondo
che compare altrove nel capitolo, il numero di token di un prompt, è invece un
conteggio. Dopo la normalizzazione i due embedding stanno sulla sfera unitaria,
e il loro prodotto scalare $\langle \mathbf{I}_i, \mathbf{T}_j \rangle$ è
esattamente il coseno dell'angolo fra i due, un numero in $[-1, 1]$.

Il compito di pretesto è una classificazione a $B$ vie *definita dal batch
stesso*: data l'immagine $i$, si deve stabilire quale delle $B$ didascalie
presenti nel batch sia la sua. Non esiste alcuna ontologia fissata a priori, e
il «vocabolario» delle descrizioni è aperto quanto la lingua. L'articolo
originale chiama questo tipo di apprendimento *supervisione dal linguaggio
naturale* (*natural language supervision*), e osserva che la letteratura lo
descrive di volta in volta come non supervisionato, auto-supervisionato,
debolmente supervisionato o supervisionato. Qualunque nome gli si dia,
l'etichetta è la didascalia che accompagna l'immagine.

La loss appartiene alla famiglia contrastiva, che la {doc}`sezione su JEPA
</WorldModels/jepa>` metterà accanto a quella generativa e a quella predittiva
nello spazio latente. Una loss contrastiva fa apprendere una geometria: avvicina
i vettori di ciò che va insieme e allontana quelli di ciò che non va insieme.

`````

La matrice della {numref}`fig-clip-matrice` mostra perché conta la dimensione
del batch $B$. Ogni riga contiene una coppia giusta, il positivo, e $B - 1$
coppie sbagliate, i negativi, cioè gli abbinamenti che il caso ha riunito nello
stesso batch. Se si passa da $B$ a $2B$ coppie, i negativi diventano $2B - 1$,
e riconoscere il positivo diventa più difficile. Il costo di un $B$ grande è
l'argomento del paragrafo «La temperatura e il batch», ed è il vincolo da cui
nascerà SigLIP.

```{figure} ../figures/vlm-contrastivo.svg
:name: fig-vlm-contrastivo
:alt: A sinistra due torri, l'encoder delle immagini e l'encoder del testo, che producono ciascuno un vettore normalizzato; le due frecce convergono in uno spazio condiviso rappresentato come una sfera unitaria su cui i due vettori sono vicini. A destra la matrice quattro per quattro delle similarità coseno del batch, con la diagonale piena di terracotta e i valori più alti, e tutte le altre celle chiare con valori bassi.
:width: 85%

Due encoder e un solo spazio condiviso. Le similarità di un batch di $B$ coppie
formano una tabella $B \times B$, con gli abbinamenti giusti sulla diagonale e
quelli sbagliati in tutte le altre caselle. Il disegno a sinistra è
uno schema: quanto le due frecce siano davvero vicine si misura nel paragrafo
«Modality gap: un solo spazio, due quartieri», e la vicinanza reale è minore di
quella disegnata.
```

La {numref}`fig-vlm-contrastivo` mostra l'architettura che ne risulta: il
bi-encoder (detto anche *dual encoder*, o modello a due torri), già incontrato
nella {doc}`ricerca per rispondere </Transformers/rag>`. Durante il calcolo le
due reti non si scambiano alcuna informazione, e i loro risultati si combinano
solo alla fine, nel prodotto scalare fra i due embedding. Il prodotto
scalare è la somma dei prodotti delle componenti corrispondenti, e per vettori
di lunghezza uno coincide con il coseno dell'angolo fra loro.

## La loss simmetrica: l'esame si fa in due sensi

La loss deve far crescere i valori sulla diagonale della matrice e far
diminuire tutti gli altri. Per ottenerlo si usa la cross-entropy, cioè il
logaritmo della probabilità che il modello assegna alla risposta giusta,
cambiato di segno. Le probabilità di una riga si ricavano dalle sue similarità
con la softmax, la stessa funzione che nell'attenzione trasforma i punteggi in
pesi. Ogni riga diventa così una classificazione a risposta multipla definita
dal batch stesso, in cui le $B$ didascalie presenti svolgono il ruolo delle
classi.

`````{tab} Elementare

Guarda la griglia della figura una riga alla volta. La prima riga è
un'interrogazione a risposta multipla: «ecco l'immagine numero uno, quale delle
quattro didascalie è la sua?». Il modello risponde con quattro numeri, e in
questa riga la risposta giusta è la prima casella, quella sulla diagonale. Per
ogni risposta il modello riceve una penalità, che dipende da quanto ha ritenuto
probabile la risposta giusta: se le ha dato il 90% di fiducia la penalità è
piccolissima, se le ha dato il 25%, come chi tira a caso fra quattro, la
penalità è grande.

I quattro numeri della riga nascono come somiglianze fra $-1$ e $+1$. La
softmax, la stessa operazione che nell'attenzione decide quanto guardare ogni
parola, li trasforma in percentuali di fiducia che sommate fanno cento. Poiché
il totale è sempre cento, [la fiducia che manca alla didascalia giusta è andata
a un'altra, quasi sempre alla didascalia sbagliata che le somiglia di
più]{.pt-matita}. Il modello concentra la correzione su quella, e trascura le
due didascalie che non c'entravano niente.

Poi lo stesso esame si ripete sulle colonne: «ecco la didascalia numero uno,
quale delle quattro immagini descrive?». Le due interrogazioni non sono
equivalenti, perché una didascalia può essere la più adatta a una foto senza
che quella foto sia la più adatta alla didascalia. Per questo si fanno entrambe
e si calcola la media delle due penalità: da qui il nome di loss
**simmetrica**.

`````

`````{tab} Superiore

La forma generale di questa loss è la InfoNCE {cite}`oord2018representation`,
già incontrata per SimCLR nella {doc}`sezione sull'imparare senza etichette
</VisioneArtificiale/senza-etichette>` e per gli embedding di frasi nella
{doc}`sezione sulla rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>`. Qui indichiamo con
$\mathbf{u}$ l'ancora e con $\mathbf{v}^{+}$ il suo positivo:

$$
\mathcal{L}_{\text{InfoNCE}} = - \,\mathbb{E}\!\left[\,
\log \frac{\exp\big(s(\mathbf{u}, \mathbf{v}^{+})/\tau\big)}
{\sum_{k=1}^{B} \exp\big(s(\mathbf{u}, \mathbf{v}_k)/\tau\big)} \right],
$$

dove $\mathbf{u}$ è l'ancora ($\mathbf{z}_i$ in SimCLR, $\mathbf{a}$ negli
embedding di frasi), $\mathbf{v}^{+}$ il suo positivo,
$\mathbf{v}_1, \dots, \mathbf{v}_B$ l'insieme dei candidati (il positivo più
$B-1$ negativi), $s(\cdot, \cdot)$ una misura di compatibilità e $\tau > 0$ la
temperatura. La InfoNCE è, letteralmente, una cross-entropy su un
problema di classificazione a $B$ vie, in cui la classe corretta è «il
positivo». Nell'articolo originale la compatibilità è una qualsiasi funzione di
punteggio; la $\tau$ esplicita appartiene alla variante basata sulla
similarità del coseno, che è quella adottata da CLIP e da tutte le formule
seguenti.

In CLIP l'ancora è l'embedding di un'immagine, i candidati sono le $B$
didascalie del batch e la compatibilità è il coseno. Nella direzione immagine
→ testo si ha:

$$
\ell^{\,\mathrm{I}\to\mathrm{T}}_i = - \log
\frac{\exp\big(\langle \mathbf{I}_i, \mathbf{T}_i \rangle / \tau\big)}
{\sum_{j=1}^{B} \exp\big(\langle \mathbf{I}_i, \mathbf{T}_j \rangle / \tau\big)},
$$

e, simmetricamente, nella direzione testo → immagine, in cui si scorre la
colonna $i$ invece della riga $i$:

$$
\ell^{\,\mathrm{T}\to\mathrm{I}}_i = - \log
\frac{\exp\big(\langle \mathbf{I}_i, \mathbf{T}_i \rangle / \tau\big)}
{\sum_{k=1}^{B} \exp\big(\langle \mathbf{I}_k, \mathbf{T}_i \rangle / \tau\big)}.
$$

La loss finale è la media delle due:

$$
\mathcal{L} = \frac{1}{2B} \sum_{i=1}^{B}
\Big( \ell^{\,\mathrm{I}\to\mathrm{T}}_i + \ell^{\,\mathrm{T}\to\mathrm{I}}_i \Big).
$$

Qui $B$ è la dimensione del batch (la lettera $N$ conta già le tessere di
un'immagine), $\mathbf{I}_i$ e $\mathbf{T}_j$ sono gli embedding normalizzati,
$\langle \mathbf{I}_i, \mathbf{T}_j \rangle$ la loro similarità del coseno e
$\tau$ la temperatura. Si noti che il numeratore è lo stesso nelle due
direzioni, perché in entrambe corrisponde alla coppia vera $(i,i)$; cambia
solo l'insieme rispetto a cui si normalizza, che è quello delle didascalie
a immagine fissata oppure quello delle immagini a didascalia fissata.

Il gradiente fa crescere il coseno della diagonale e decrescere quelli fuori
dalla diagonale, con un'intensità che dipende da quanto ciascun negativo è già
vicino. Detti $s_{ij} = \langle \mathbf{I}_i, \mathbf{T}_j \rangle$ e $p_{ij}$
la probabilità che la softmax della riga $i$ assegna alla didascalia $j$, si ha
$\partial \ell^{\,\mathrm{I}\to\mathrm{T}}_i / \partial s_{ij} = (p_{ij} -
\mathbb{1}_{[j = i]})/\tau$, come per SimCLR: un negativo riceve un gradiente
proporzionale alla probabilità che la softmax gli assegna. [È la proprietà,
tipica della softmax, di concentrarsi soprattutto sui concorrenti
credibili]{.pt-matita}.

`````

## Quattro coppie, fatte a mano

Nella loss c'è anche un parametro, la temperatura $\tau$. Prima della softmax
ogni similarità si divide per $\tau$, e la divisione amplifica le differenze fra
le similarità, tanto più quanto più $\tau$ è piccola.

Per vederne l'effetto consideriamo un batch minuscolo, $B = 4$: quattro
immagini e le loro quattro didascalie. Nella tabella delle similarità le righe
$\mathbf{I}_1 \dots \mathbf{I}_4$ sono le quattro immagini e le colonne
$\mathbf{T}_1 \dots \mathbf{T}_4$ le quattro didascalie. Ogni cella riporta
quanto quell'immagine e quella didascalia si somigliano, su una scala che va da
$-1$ (vettori agli antipodi) a $+1$ (vettori nello stesso punto); le quattro
coppie vere sono in grassetto.

I valori, plausibili per un modello a metà dell'addestramento, sono intorno a
$0{,}3$ per le coppie vere e fra $0$ e $0{,}15$ per le altre:

| somiglianza | $\mathbf{T}_1$ | $\mathbf{T}_2$ | $\mathbf{T}_3$ | $\mathbf{T}_4$ |
|---|---|---|---|---|
| $\mathbf{I}_1$ | **0,30** | 0,10 | 0,05 | 0,02 |
| $\mathbf{I}_2$ | 0,08 | **0,28** | 0,12 | 0,04 |
| $\mathbf{I}_3$ | 0,04 | 0,15 | **0,32** | 0,09 |
| $\mathbf{I}_4$ | 0,06 | 0,03 | 0,10 | **0,26** |

`````{tab} Elementare

Nella prima riga la coppia giusta ha somiglianza $0{,}30$, e la migliore delle
sbagliate $0{,}10$. Le differenze sono piccole, e quanto pesino lo stabilisce
la temperatura: prima che i punteggi diventino percentuali di fiducia, ne
amplifica le differenze, e le amplifica tanto più quanto più il suo valore è
basso. La temperatura, infatti, è un divisore, e dividere per un numero
piccolo ingrandisce.

CLIP parte da una temperatura bassa, $0{,}07$, che ingigantisce quel piccolo
vantaggio. Il calcolo si può rifare con una calcolatrice, e segue i tre passi
della softmax.

Primo passo: si divide ogni somiglianza per la temperatura, cioè per $0{,}07$,
il che equivale a moltiplicarla per poco più di quattordici. La riga diventa
$4{,}29$, $1{,}43$, $0{,}71$ e $0{,}29$.

Secondo passo: a ogni numero si applica l’esponenziale, il tasto $e^x$ della
calcolatrice, che fa crescere i numeri grandi molto più di quelli piccoli. Così
$4{,}29$ diventa $73$, mentre $1{,}43$ diventa appena $4{,}2$ e gli altri due
ancora meno.

Terzo passo: si calcola quale frazione del totale rappresenta ciascun numero.
Il totale è poco più di $80$, e alla coppia giusta ne spettano $73$, cioè il
91% della fiducia.

La penalità della riga si ricava da questa frazione con il logaritmo naturale
(il tasto $\ln$, che annulla l'effetto dell'esponenziale), cambiato di segno
perché il risultato sia positivo: più alta è la frazione, più bassa è la
penalità. Al 91% la penalità vale circa $0{,}1$; se il modello tirasse a caso,
dando il 25% a ciascuna delle quattro didascalie, varrebbe $1{,}386$. Facendo
la media sulle quattro righe, e poi anche sulle colonne, la penalità
complessiva è $0{,}148$.

Ora portiamo la temperatura da $0{,}07$ a $0{,}5$, senza cambiare nemmeno una
somiglianza. Alzare la temperatura *riduce* l'amplificazione, che qui quasi
sparisce: alla coppia giusta va il 35% della fiducia, e a ciascuna delle tre
sbagliate fra il 20 e il 24%. La penalità sale a $1{,}082$, non lontana da
$1{,}386$. La tabella è la stessa e l'ordine resta corretto, eppure [con la
temperatura alta la penalità è quasi i quattro quinti di quella di chi tira a
caso, con la temperatura bassa circa un decimo]{.pt-matita}.

`````

`````{tab} Superiore

Con la temperatura iniziale di CLIP, $\tau = 0{,}07$, le similarità del coseno
della prima riga, divise per $\tau$, danno i logit $0{,}30/0{,}07 = 4{,}29$,
$1{,}43$, $0{,}71$ e $0{,}29$. Esponenziando si ottengono $72{,}7$, $4{,}17$,
$2{,}04$ e $1{,}33$, la cui somma è $80{,}2$. Le probabilità sono
$0{,}906$, $0{,}052$, $0{,}025$ e $0{,}017$, e la loss della riga è
$-\log 0{,}906 = 0{,}099$; i logaritmi sono naturali, come richiede la forma
esponenziale della softmax. Ripetendo il calcolo per le altre tre righe e
facendo la media, la loss nella direzione immagine → testo vale $0{,}147$,
quella sulle colonne $0{,}148$ e la loss simmetrica $0{,}148$.

Rifacciamo ora il calcolo senza cambiare nessuna similarità, alzando solo
la temperatura a $\tau = 0{,}5$. Dividendo per $0{,}5$ ed esponenziando come
prima, le probabilità della prima riga diventano $0{,}351$, $0{,}235$,
$0{,}213$ e $0{,}201$: la coppia giusta è ancora in testa, ma con un margine
minimo, e la loss simmetrica sale a $1{,}082$. Per confronto, un modello che
scegliesse a caso fra quattro didascalie avrebbe una loss di
$\log 4 = 1{,}386$. [Con $\tau = 0{,}5$ questa matrice, che pure è ordinata
correttamente, ha una loss pari al $78\%$ di quella di un modello che sceglie a
caso]{.pt-matita} ($1{,}082$ contro $1{,}386$); con $\tau = 0{,}07$ la loss è
pari all’$11\%$.

`````

## La temperatura e il batch

Il confronto fra le due temperature mostra che [la temperatura incide in modo
sostanziale sull'addestramento: decide *quanto* piccole differenze di
similarità diventano grandi differenze di probabilità, e quindi che cosa il
modello si sforza di correggere]{.pt-matita}.

`````{tab} Elementare

Nel gioco dell'esame, la temperatura è la severità dell'esaminatore, che
decide quanto distinguere fra una risposta e l'altra. Un esaminatore mite, che
corrisponde a una temperatura alta, dà a tutti voti quasi uguali: che la
risposta giusta sia nettamente davanti alle altre o appena alla pari, il voto
cambia pochissimo, e il modello non ha alcun motivo di allargare il
vantaggio. Un esaminatore severo, che corrisponde a una temperatura bassa,
amplifica ogni differenza: essere appena davanti vale molto, essere appena
dietro porta una penalità altissima, e il modello è spinto ad allargare il
margine.

Nei conti sulle quattro coppie il modello era in vantaggio in tutte e quattro
le righe. L'esaminatore severo ha visto e premiato quel piccolo vantaggio, con
una penalità di $0{,}15$; quello mite non se n'è nemmeno accorto, e ha dato
una penalità di $1{,}08$. Con un modello in svantaggio sarebbe andata al
contrario, perché l'esaminatore severo lo avrebbe punito duramente.

Chi progetta il modello non sceglie la severità: è un numero che il modello
impara insieme a tutto il resto, come i pesi. Sulle coppie già messe nell'ordine
giusto, però, abbassare la temperatura fa scendere la penalità senza che il
modello abbia imparato niente; per questo le si impone un limite inferiore. In
CLIP la temperatura parte da $0{,}07$ e a fine addestramento è ferma su quel
limite, $0{,}01$: l'esaminatore è diventato sette volte più severo di quando
era partito.

Il secondo numero che conta è quante didascalie sbagliate ci sono nel mucchio
sul tavolo. Indovinare fra quattro è facile, e un modello che sbaglia poco
impara poco; più il mucchio cresce, più l'esame si fa difficile, e CLIP lavora
con mucchi dell'ordine di trentamila didascalie.

Un mucchio grande, però, richiede uno sforzo che cresce più in fretta del
mucchio stesso. Le caselle della tabella sono $B$ righe per $B$ colonne: se le
coppie raddoppiano, le caselle diventano quattro volte tante, e vanno
tenute sotto gli occhi tutte insieme, perché per calcolare le percentuali di
una riga bisogna avere davanti la riga intera.

Una macchina sola non ha abbastanza memoria per trentamila coppie: il lavoro
si divide fra centinaia di schede grafiche, e a ogni passo i pezzi vanno
radunati e poi ridistribuiti. Raddoppiando il mucchio, quindi, la memoria
occupata dalla tabella diventa quattro volte tanto, mentre la difficoltà
dell'esame cresce molto lentamente, come il logaritmo. Per questo i mucchi
molto grandi richiedono molte risorse e portano poco vantaggio.

`````

`````{tab} Superiore

In CLIP la temperatura $\tau$ è appresa. Più precisamente, il parametro
ottimizzato è il logaritmo del fattore di scala $1/\tau$, in modo che la scala
resti positiva senza vincoli espliciti. Il parametro si inizializza al valore
corrispondente a $\tau = 0{,}07$, e alla scala si impedisce di superare $100$,
perché altrimenti l'ottimizzazione tenderebbe a farla crescere senza limite.
Una temperatura che tende a zero, infatti, rende la loss arbitrariamente
piccola sulle coppie già ordinate bene e il gradiente instabile;
nell'articolo originale il tetto è motivato dall'instabilità osservata durante
l'addestramento.

L'effetto di $\tau$ sulla distribuzione dei pesi è quello mostrato dal calcolo
sulle quattro coppie: al diminuire della temperatura la softmax diventa più
piccata, e la penalità si concentra sui negativi difficili, quelli il cui
coseno è vicino a quello del positivo.

Il valore $0{,}07$ è il punto di partenza. Nel modello pubblicato la
scala appresa è ferma sul tetto, cioè $\tau = 1/100 = 0{,}01$, sette volte più
piccola del valore iniziale: lasciata libera, l'ottimizzazione raggiunge il
vincolo e vi si ferma. Questo valore finale servirà nel paragrafo «Modality
gap: un solo spazio, due quartieri» per spiegare perché le due nuvole di punti
restano distanti.

Il secondo parametro strutturale è la dimensione del batch $B$. Il denominatore
della InfoNCE somma sui candidati presenti nel batch: i negativi sono gli
altri elementi del batch stesso e non un insieme costruito a parte. Con $B$
piccolo il compito è banale (la loss di un modello che sceglie a caso è
$\log B$, che con $B = 4$ vale $1{,}39$) e il segnale di apprendimento è
povero; al crescere di $B$ il compito diventa più selettivo, perché il positivo
va distinto da un numero maggiore di candidati.

Come per SimCLR, la InfoNCE fornisce un limite inferiore all'informazione
mutua fra immagine e didascalia,
$\mathcal{I}(\mathbf{u}; \mathbf{v}) \ge \log B - \mathcal{L}_{\text{InfoNCE}}$
{cite}`oord2018representation`, a condizione che i negativi siano campioni
indipendenti. Questo limite non può superare $\log B$: con $B = 4$ il
tetto è $1{,}39$ nat, con $B = 32\,768$ è circa $10{,}4$. Il batch determina
così quanta informazione la loss può certificare, e raddoppiarlo
alza il tetto di appena $\log 2 \approx 0{,}69$ nat.

CLIP si addestra con batch da $32\,768$ coppie, distribuiti su centinaia di
GPU, e il costo dipende dalla struttura della loss. La matrice di similarità è
$B \times B$, e la memoria che occupa cresce con il quadrato del batch: per
$B = 32\,768$ sono $1{,}07 \cdot 10^{9}$ elementi, pari a $4{,}3$ GB in
precisione singola. Il calcolo, invece, richiede $2B^2 d$ operazioni ed è
trascurabile rispetto a quello delle due torri: circa lo $0{,}2\%$ per CLIP
con un ViT-B/32 ed embedding da $d = 512$. CLIP calcola la matrice a blocchi,
e ogni GPU si occupa della propria parte. La normalizzazione della softmax
richiede comunque che ogni riga veda *tutte* le colonne, e quindi che a ogni
passo si radunino gli embedding di tutti i dispositivi. È questo il vincolo
che SigLIP elimina, nel paragrafo «Sì o no, una casella alla volta».

`````

## La loss in dieci righe

In PyTorch l'intera loss si scrive in una sola funzione. Gli embedding arrivano
dai due encoder come due matrici $(B, d)$, con una riga per elemento del batch,
e la funzione esegue una normalizzazione, un prodotto fra matrici e due
cross-entropy.

```python
import torch
from torch import nn
import torch.nn.functional as F

# la temperatura si impara: il parametro e' log(1/tau), cosi' la scala,
# che si ottiene esponenziando, e' positiva per costruzione
logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())


def loss_contrastiva(emb_img, emb_txt, logit_scale):
    """emb_img, emb_txt: due tensori (B, d), una riga per elemento del batch."""
    # 1. sulla sfera unitaria: il prodotto scalare diventa un coseno
    I = F.normalize(emb_img, dim=-1)
    T = F.normalize(emb_txt, dim=-1)

    # 2. matrice B x B dei coseni, riscalata dalla temperatura (con il tetto)
    scala = logit_scale.exp().clamp(max=100.0)
    logits = scala * (I @ T.t())

    # 3. la risposta giusta e' sempre sulla diagonale: 0, 1, 2, ... B-1
    bersagli = torch.arange(len(I), device=I.device)

    # 4. una cross-entropy sulle righe, una sulle colonne, e si media
    perdita_i2t = F.cross_entropy(logits, bersagli)
    perdita_t2i = F.cross_entropy(logits.t(), bersagli)
    return (perdita_i2t + perdita_t2i) / 2


# La funzione alla prova: otto embedding ortogonali, prima con le coppie giuste
# sulla diagonale, poi con le didascalie spostate di un posto
base = torch.eye(8)
print(f"coppie giuste: {loss_contrastiva(base, base, logit_scale):.2f}")
print(f"didascalie spostate di un posto: "
      f"{loss_contrastiva(base, base.roll(1, dims=0), logit_scale):.2f}")

# Gli stessi conti fatti a mano poco fa: si parte direttamente dalla tabella
# delle somiglianze, saltando i due encoder.
somiglianze = torch.tensor([[0.30, 0.10, 0.05, 0.02],
                            [0.08, 0.28, 0.12, 0.04],
                            [0.04, 0.15, 0.32, 0.09],
                            [0.06, 0.03, 0.10, 0.26]])
bersagli = torch.arange(4)
for tau in (0.07, 0.5):
    logits = somiglianze / tau
    perdita = (F.cross_entropy(logits, bersagli)
               + F.cross_entropy(logits.t(), bersagli)) / 2
    print(f"tau = {tau}: loss simmetrica = {perdita:.3f}")
```

```text
coppie giuste: 0.00
didascalie spostate di un posto: 14.29
tau = 0.07: loss simmetrica = 0.148
tau = 0.5: loss simmetrica = 1.082
```

Le prime due righe dell'uscita mettono alla prova la funzione sui due casi
estremi. Quando le coppie giuste stanno sulla diagonale e le altre coppie non
hanno alcuna similarità, la loss è praticamente zero. Quando ogni didascalia è
spostata sull'immagine accanto, ogni riga assegna tutto il punteggio,
$1/0{,}07 = 14{,}29$, alla coppia sbagliata, e la loss vale praticamente quel
numero. Le ultime due righe rifanno i calcoli sulla tabella delle similarità:
con la stessa matrice e la stessa loss, cambiando solo la temperatura, si
ottengono $0{,}148$ e $1{,}082$, gli stessi valori dei calcoli a mano.

Nel codice non compaiono etichette, numero di classi o testa di
classificazione: [l'unica informazione di supervisione è l'ordine delle righe,
cioè il fatto che la didascalia $i$ accompagnava l'immagine $i$]{.pt-matita}.

## Modality gap: un solo spazio, due quartieri

Dopo l'addestramento una foto e la sua didascalia sono vicine nello spazio
condiviso, ma la parola «vicine» va presa con cautela: misurata su un modello
CLIP pubblico, la distanza fra le due è maggiore di quella che ci si
aspetterebbe.

`````{tab} Elementare

Prendiamo ottanta fotografie, otto per ciascuno di dieci soggetti (aerei,
gatti, cavalli, navi e così via), e quaranta didascalie; diamole a un modello
CLIP pubblico e misuriamo tutte le somiglianze. Fra una fotografia e la
didascalia che il modello stesso sceglie per lei la somiglianza è circa
$0{,}3$, mentre fra due fotografie del mucchio è circa $0{,}76$. Ogni foto
è molto più vicina a una foto qualunque che alla frase che la descrive.

Non si tratta di un guasto, e il meccanismo funziona lo stesso. Sulle stesse
ottanta immagini il classificatore scritto a parole, in cui le dieci categorie
diventano dieci frasi e per ogni foto si sceglie la frase più vicina, indovina
nove volte su dieci. Il confronto che conta è sempre «con quale delle dieci
frasi va meglio questa foto?», e mai «quanto è vicina questa foto a questa
frase, in assoluto»: la graduatoria fra le frasi è giusta, e per classificare
basta questa.

Immagini e frasi stanno insomma sulla stessa mappa, ma in due quartieri: le
fotografie da una parte, le frasi dall'altra, e i due gruppi non si toccano
mai. Basta una sola linea per separarli, senza lasciare dalla parte sbagliata
nemmeno uno dei centoventi punti. L'addestramento, del resto, non ha mai
chiesto ai due quartieri di mescolarsi: ha chiesto soltanto che, dentro il
quartiere delle frasi, quella giusta stesse davanti a tutte le altre, e il
modello ci riesce benissimo.

I due quartieri, per giunta, erano separati fin dall'inizio. Due reti appena
costruite, prima ancora di essere addestrate, collocano i loro punti in angoli
diversi della mappa, e nell'addestramento niente le obbliga a spostarli. Anzi,
con l'esaminatore severo di CLIP, e con le molte coppie del web in cui foto e
frase hanno poco a che fare l'una con l'altra, spostare a mano un quartiere
sopra l'altro fa salire la penalità; con un esaminatore mite, invece,
avvicinarli la fa scendere.

Ne segue una regola pratica: [la somiglianza fra una foto e una frase non si
confronta con quella fra due foto]{.pt-matita}. Le due misure sono come due
righelli con lo zero in posti diversi, e chi fissa una soglia guardando le
somiglianze fra foto e la applica a quelle fra foto e frasi sbaglia
sistematicamente.

`````

`````{tab} Superiore

Il fenomeno si chiama **modality gap**, ed è descritto in modo sistematico da
Liang e colleghi {cite}`liang2022mind`, che trovano le due modalità tenute a
distanza l'una dall'altra nello spazio che condividono. Per misurarlo si usa
il modello `clip-vit-base-patch32` su ottanta fotografie di
CIFAR-10 (otto per ciascuna delle dieci classi, scelte con un seme fisso), su
quaranta didascalie costruite con quattro template per classe (del tipo
`a photo of a {classe}`) e su dieci didascalie in italiano, una per classe.

```{code-block} python
:class: pt-lento

# pt-lento non per il tempo, ma per i circa 600 MB di pesi e i 170 MB di
# CIFAR-10 da scaricare la prima volta: dopo, restano nella cache locale.
import numpy as np
import torch
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from transformers import CLIPModel, CLIPProcessor

nome = "openai/clip-vit-base-patch32"
modello = CLIPModel.from_pretrained(nome).eval()
processore = CLIPProcessor.from_pretrained(nome)
cifar = torchvision.datasets.CIFAR10(root="data", train=False, download=True)

# ottanta immagini, otto per classe, scelte con un seme fisso
rng = np.random.default_rng(4)
etichette = np.array(cifar.targets)
indici = np.concatenate([rng.choice(np.where(etichette == k)[0], 8,
                                      replace=False) for k in range(10)])
y = etichette[indici]

# quaranta didascalie, quattro stampi per classe (la classe k sta in 4k..4k+3),
# e dieci didascalie in italiano, una per classe
stampi = ["a photo of a {}", "a picture of a {}", "an image of a {}",
          "a low resolution photo of a {}"]
frasi = [s.format(c) for c in cifar.classes for s in stampi]
italiano = ["una foto di un aereo", "una foto di un'automobile",
            "una foto di un uccello", "una foto di un gatto",
            "una foto di un cervo", "una foto di un cane",
            "una foto di una rana", "una foto di un cavallo",
            "una foto di una nave", "una foto di un camion"]

with torch.no_grad():
    entrata = processore(text=frasi + italiano,
                         images=[cifar[i][0] for i in indici],
                         return_tensors="pt", padding=True)
    uscita = modello(**entrata)
I = uscita.image_embeds.numpy()            # (80, 512), gia' normalizzati
T = uscita.text_embeds.numpy()[:40]        # le quaranta in inglese
T_it = uscita.text_embeds.numpy()[40:]     # le dieci in italiano

S = I @ T.T                                # coseni immagine-didascalia
print(f"distanza fra i centroidi: {np.linalg.norm(I.mean(0) - T.mean(0)):.2f}")
print(f"coseno medio con la didascalia migliore: {S.max(axis=1).mean():.2f}")
print(f"coseno medio fra due immagini: "
      f"{(I @ I.T)[np.triu_indices(80, 1)].mean():.2f}")

X = np.vstack([I, T])
modalita = np.array([0] * 80 + [1] * 40)   # 0 = immagine, 1 = testo
acc = cross_val_score(LogisticRegression(max_iter=1000), X, modalita, cv=5)
print(f"immagine o testo? accuratezza in validazione incrociata: "
      f"{acc.mean():.2f}")

# un solo prompt per classe, il primo dei quattro stampi
zero_shot = ((I @ T[0::4].T).argmax(axis=1) == y).mean()
print(f"zero-shot, un prompt per classe in inglese: {zero_shot:.2f}")
zero_shot_it = ((I @ T_it.T).argmax(axis=1) == y).mean()
print(f"zero-shot, un prompt per classe in italiano: {zero_shot_it:.2f}")
```

```text
distanza fra i centroidi: 1.08
coseno medio con la didascalia migliore: 0.30
coseno medio fra due immagini: 0.76
immagine o testo? accuratezza in validazione incrociata: 1.00
zero-shot, un prompt per classe in inglese: 0.90
zero-shot, un prompt per classe in italiano: 0.70
```

La distanza fra i due centroidi vale $1{,}08$, su una scala in cui il massimo
possibile è $2$, perché gli embedding stanno sulla sfera unitaria. Il coseno
medio con la
didascalia migliore è $0{,}30$, contro $0{,}76$ fra due immagini qualunque. Le
due nuvole non si sovrappongono affatto: una regressione logistica
distingue un'immagine da un testo senza commettere un solo errore in
validazione incrociata. Eppure, con un solo prompt per classe in inglese, la
classificazione zero-shot a dieci vie arriva al 90%: il divario non le
impedisce di funzionare.

Cambiando il seme, cioè le otto immagini scelte per ogni classe, le prime
quattro righe dell'uscita non si spostano di più di un centesimo, mentre lo
zero-shot in inglese varia di qualche punto da un seme all'altro. Il valore
$0{,}76$ è alto perché le immagini di CIFAR-10 sono $32 \times 32$, e si
somigliano fra loro più di quanto si somiglino fotografie a piena risoluzione;
su queste il valore è in genere più basso, ma la forbice non si chiude.

L'ampiezza del divario dipende dal modello, dai dati e dalla temperatura. Con
$\tau$ bassa, come in CLIP, la loss lo mantiene; con $\tau$ alta, nelle prove
di Liang e colleghi, un fine-tuning lo riduce fino a chiuderlo.

Il divario non è un difetto dell'ottimizzazione, perché la InfoNCE non
contiene alcun termine che premi la vicinanza assoluta fra le due modalità:
vincola l'ordine e i margini dentro ogni riga e dentro ogni colonna. Liang e
colleghi individuano tre fattori all'origine del divario. Il primo è
l'inizializzazione, con l’**effetto cono** (*cone effect*): una rete profonda
non addestrata concentra le proprie uscite in un cono stretto, e due reti
diverse producono due coni diversi. Il secondo è la temperatura bassa: a
$\tau = 0{,}01$, il valore finale
di CLIP, avvicinare a mano le due nuvole fa aumentare la loss (nella loro prova
il divario di partenza è il minimo globale), mentre con $\tau$ più alta il
minimo si sposta verso la sovrapposizione. Il terzo sono le coppie mal
appaiate, frequenti nei dati del web, che a temperatura bassa creano la
struttura che respinge la sovrapposizione.

Ne derivano due conseguenze pratiche. La prima è che [i coseni cross-modali e
quelli intra-modali stanno su scale diverse: non si confrontano fra loro
e non si mescolano in un'unica soglia]{.pt-matita}. La seconda è che le
operazioni che presuppongono uno spazio omogeneo, come il centroide fra
un'immagine e un testo, un $k$-means su vettori misti o una soglia assoluta di
appartenenza, non godono della garanzia che il coseno offre dentro una sola
modalità, e vanno verificate caso per caso. Resta invece lecito l’$\arg\max$
dentro una modalità sola, come la scelta della didascalia migliore per una data
immagine, ed è ciò che serve alla classificazione zero-shot.

`````

## Il classificatore che si scrive a parole

Alla fine dell'addestramento il modello sa fare una cosa soltanto: dire quanto
un'immagine e un testo si somigliano. Usata con criterio, questa capacità basta
a costruire un classificatore senza alcun addestramento supplementare.

`````{tab} Elementare

Vuoi distinguere gatti, cani e tram? Non serve raccogliere foto né riaddestrare
niente. Scrivi tre frasi: «una foto di un gatto», «una foto di un cane», «una
foto di un tram». A dire il vero è meglio scriverle in inglese, perché il CLIP
originale ha imparato su didascalie inglesi: in italiano funziona, ma molto
peggio. Dai le tre frasi all'encoder di testo, che ti restituisce tre liste di
numeri, e dai la tua immagine all'encoder di immagini, che ti restituisce una
lista sola. Poi guardi a quale delle tre liste è più vicina quella
dell'immagine: calcoli tre volte la somiglianza, il numero fra $-1$ e $+1$, e
tieni la più alta.

Se domani ti serve anche «una foto di un vaporetto», aggiungi una frase: [il
classificatore ha guadagnato una classe in un secondo, senza una sola immagine
di vaporetto]{.pt-matita}.

Questo modo di classificare si chiama **zero-shot**, «a zero esempi», e
usa la stessa operazione dell'addestramento, l'appaiamento, con didascalie
scritte da te. Le tre liste di numeri sono i pesi del classificatore. Di solito
i pesi si stimano a poco a poco su migliaia di foto etichettate; qui invece li
produce l'encoder di testo, leggendo una frase.

Nel 2021 fece molta impressione il risultato su ImageNet: il classificatore
scritto a parole, senza aver visto nemmeno una delle 1,28 milioni di immagini
etichettate, raggiungeva la stessa accuratezza di una ResNet-50 addestrata su
quelle immagini.

La risposta del classificatore, però, cambia a seconda di come scrivi la frase.
«Una foto di un gatto» funziona meglio della sola parola «gatto», perché il
modello ha imparato dalle didascalie del web, che sono frasi: una parola
isolata è per lui un testo un po’ diverso da quelli su cui si è addestrato. C'è
poi l'ambiguità: «gru», da sola, può indicare l'uccello o la macchina da
cantiere, mentre «una foto di una gru, l'uccello» risolve il dubbio. Scegliere
bene la frase fa guadagnare, su ImageNet, poco più di un punto di risposte
giuste.

Un secondo accorgimento consiste nel non affidarsi a una formulazione sola. Per
la stessa classe si scrivono ottanta frasi diverse («una foto di un gatto», «un
primo piano di un gatto», «una foto sfocata di un gatto»), si calcola la media
delle ottanta liste di numeri e si usa la media come pesi della classe. Le
particolarità di ciascuna frase si compensano a vicenda, e resta ciò che le
ottanta frasi hanno in comune, il concetto. Questo accorgimento fa
guadagnare altri tre punti e mezzo senza alcun costo aggiuntivo al momento di
classificare, perché la media si calcola una volta sola, prima di guardare
qualunque fotografia.

Il metodo ha però dei limiti. Il classificatore scritto a parole è nettamente
inferiore a uno addestrato su foto etichettate quando le foto somigliano poco a
quelle che sul web hanno accanto una didascalia: le immagini da satellite, i
vetrini di un laboratorio di analisi, i segnali stradali. Lo stesso accade
quando bisogna contare gli oggetti.

`````

`````{tab} Superiore

Dato un insieme di classi candidate $\{c_1, \dots, c_K\}$, per ciascuna classe
si costruisce un prompt (ad esempio `a photo of a {c_k}`), lo si passa
all'encoder di testo e si normalizza l'uscita, ottenendo
$\mathbf{T}_1, \dots, \mathbf{T}_K$. La lingua del prompt conta: il CLIP
originale è addestrato e valutato su testo inglese, e con prompt in italiano ha
prestazioni molto inferiori, come mostra l'ultima riga dell'uscita nel
paragrafo «Modality gap: un solo spazio, due quartieri» ($0{,}70$ contro
$0{,}90$ sulle stesse ottanta immagini). Per altre lingue serve un modello
multilingue, oppure la traduzione delle etichette. La predizione per
un'immagine con embedding $\mathbf{I}$ è

$$
\hat{y} = \arg\max_{k \in \{1, \dots, K\}} \; \langle \mathbf{I}, \mathbf{T}_k \rangle .
$$

L'articolo originale {cite}`radford2021learning` osserva che [questa è una
regressione logistica multinomiale con ingressi e pesi normalizzati in norma
$\ell_2$, senza bias e con temperatura]{.pt-matita}. La matrice
$[\mathbf{T}_1; \dots; \mathbf{T}_K] \in \mathbb{R}^{K \times d}$ è la matrice
dei pesi, e l'encoder di testo è una *hypernetwork*, una rete che *genera*
i pesi del classificatore a partire da una descrizione delle classi, invece di
stimarli con la discesa del gradiente su esempi etichettati.

Cambiare l'insieme delle classi significa rigenerare la matrice dei pesi, con
una passata dell'encoder di testo per ogni classe e per ogni prompt, da
eseguire una volta sola. Se i prompt di una classe sono più d'uno, la media dei
loro embedding va normalizzata di nuovo.

La scelta del prompt non è neutrale, per due ragioni. La prima è la polisemia:
un'etichetta isolata non distingue fra i propri significati (l'italiano «gru»
indica sia l'uccello sia la macchina da cantiere, e nei dataset di visione casi
simili sono la norma), mentre un contesto testuale li distingue. La seconda è
uno scarto di distribuzione: nel corpus di pre-addestramento il testo appaiato
a un'immagine è quasi sempre una frase, quindi un input composto da una sola
parola cade in una regione poco frequentata dello spazio testuale. Il rimedio è
un template fisso come `A photo of a {label}.`, che nell'articolo originale
porta un guadagno di $1{,}3$ punti su ImageNet. Mediare gli embedding di
ottanta template diversi ne aggiunge altri $3{,}5$: è una forma di ensembling
che, essendo fatta sui vettori e non sulle predizioni, non ha costo aggiuntivo
in inferenza.

Lo zero-shot ha però dei punti di rottura evidenti. L'articolo originale lo
confronta, su 27 insiemi di dati, con una regressione logistica addestrata
sulle feature di una ResNet-50: CLIP vince su 16, ma perde di 37 punti su
EuroSAT (immagini satellitari), di 34 su KITTI Distance, di 19,5 su
PatchCamelyon (patologia), di 18 su GTSRB (segnali stradali) e su CLEVRCounts
(conteggio). Sono i compiti specialistici, astratti o lontani dalla
distribuzione delle immagini del web.

La stessa geometria permette il **recupero cross-modale** (*cross-modal
retrieval*): si indicizzano gli embedding di un archivio di immagini e si
interroga l'indice con l'embedding di una frase, prendendo i $k$ più vicini,
oppure, al contrario, si cerca la didascalia più adatta a un'immagine. La
ricerca semantica di immagini, la deduplicazione e il filtraggio di corpora
enormi si basano tutti sullo stesso prodotto scalare. L'encoder di testo
addestrato in questo modo si può anche riusare altrove: in Stable Diffusion
v1 è questo encoder, congelato, a tradurre il prompt in vettori (le
versioni successive ne usano altri, o più d'uno), come descrive la
{doc}`sezione su Stable Diffusion </ModelliDiffusione/stable-diffusion>`.

`````

## Sì o no, una casella alla volta

Il vincolo del batch grande nasce dalla softmax: per normalizzare una riga
servono gli embedding di tutte le didascalie del batch. Il costo di radunarli a
ogni passo cresce con il batch, proprio mentre il metodo richiede batch
grandi.

SigLIP {cite}`zhai2023sigmoid` sostituisce la softmax di riga con una sigmoide
applicata a ciascuna coppia: ogni casella della matrice diventa una
classificazione binaria, coppia giusta o sbagliata, indipendente dalle altre
caselle.

`````{tab} Elementare

Invece di chiedere «ecco l'immagine numero uno, quale delle quattro didascalie
è la sua?», a ogni casella della tabella si fa una domanda separata: «voi due
andate insieme, sì o no?». Al posto delle otto interrogazioni del gioco
originale, quattro sulle righe e quattro sulle colonne, ci sono sedici
domande più semplici.

Il vantaggio è che per rispondere a una domanda non serve sapere niente delle
altre: nessuno deve più radunare la riga intera, e il lavoro si può dividere in
parti indipendenti. Soprattutto, il mucchio enorme non è più obbligatorio.
L'esame a scelta multipla, per essere difficile, richiedeva un mucchio grande;
una domanda sì-o-no, invece, ha senso anche da sola. Un mucchio grande resta
utile, ma solo fino a un certo punto, e oltre quel punto, anzi, peggiora le
cose.

Le risposte attese, però, sono molto squilibrate. In una tabella di quattro per
quattro le caselle con risposta «sì» sono quattro e quelle con risposta «no»
dodici; con un mucchio da quattromila coppie diventano quattromila «sì» contro
quasi sedici milioni di «no». Chi rispondesse «no» a tutto avrebbe quasi sempre
ragione senza aver imparato niente, e le prime ore di addestramento
servirebbero a scoprire questo trucco. Il rimedio è dire al
modello fin dall'inizio che «no» è di gran lunga la risposta più frequente,
così che possa dedicare l'addestramento al resto.

`````

`````{tab} Superiore

La domanda «questa immagine e questa didascalia vanno insieme?» definisce un
problema di classificazione binaria, per il quale la funzione appropriata è la
sigmoide, e non la softmax:

$$
\mathcal{L}_{\text{sig}} = - \frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B}
\log \sigma\!\Big( z_{ij} \big( t \, \langle \mathbf{I}_i, \mathbf{T}_j \rangle + b \big) \Big),
\qquad
z_{ij} = \begin{cases} +1 & i = j \\ -1 & i \neq j \end{cases}
$$

dove $\sigma$ è la funzione logistica, $t$ il fattore di scala appreso (con lo
stesso ruolo di $1/\tau$, e parametrizzato anche qui come esponenziale di un
parametro libero), $b$ un bias appreso e $z_{ij}$ l'etichetta binaria della
cella. La somma corre su tutte le $B^2$ celle, ma il divisore è $B$, in modo che
la loss misuri il costo per elemento del batch e non per cella. Il bias risolve
un problema che la softmax non aveva: in un batch le celle negative sono
$B^2 - B$ contro $B$ positive, uno sbilanciamento forte, e senza un $b$
inizializzato a un valore molto negativo (nell'articolo originale $-10$) le
prime iterazioni servirebbero tutte a correggerlo, invece che a
imparare.[^siglip-segno]

[^siglip-segno]: Nell'articolo l'equazione è stampata in un'altra forma,
$\log\frac{1}{1+e^{z_{ij}(-t\,\langle \mathbf{I}_i, \mathbf{T}_j \rangle +
b)}}$, che sviluppata dà $\log\sigma\big(z_{ij}(t\,\langle \mathbf{I}_i,
\mathbf{T}_j \rangle - b)\big)$: rispetto alla forma usata qui cambia il segno
del bias, non quello della similarità. La forma scritta qui è quella dello
pseudocodice degli autori e dell'implementazione di riferimento, ed è l'unica
compatibile con la motivazione che gli autori stessi danno per $b = -10$: con
il segno dell'articolo una casella negativa partirebbe da un costo di circa
dieci, con questo da un costo quasi nullo.

`````

La conseguenza pratica è che [ogni casella dipende da una coppia sola, e non
c'è più niente da normalizzare sull'intero batch]{.pt-matita}. Quando il batch
è distribuito su $D$ dispositivi, ciascuno calcola la loss dei propri $B/D$
esempi contro un blocco di embedding di testo alla volta, e i blocchi passano
al dispositivo vicino con $D$ permutazioni collettive, senza che si debba
radunare tutto su ciascun dispositivo. La memoria della matrice per
dispositivo scende così da $(B/D) \cdot B$, la striscia che ogni GPU calcola già
con CLIP, a $(B/D)^2$, mentre il calcolo totale resta $O(B^2 d)$.

Con la sigmoide, inoltre, la qualità del modello dipende molto meno dalla
dimensione del batch. Nelle prove degli autori con l'encoder visivo bloccato
(SigLiT), la sigmoide supera nettamente la softmax sotto le sedicimila coppie
per batch, e oltre le trentaduemila nessuna delle due migliora più molto.
Addestrando tutto da zero (SigLIP), il vantaggio sotto le trentaduemila coppie
è più piccolo, di uno o due punti; il massimo della sigmoide si raggiunge a
trentaduemila coppie e quello della softmax a novantottomila, e un batch di
trecentomila peggiora entrambe. Questi valori valgono per quelle prove e non
sono costanti di natura, ma la tendenza resta la stessa: la dimensione del
batch smette di essere un prerequisito.

Negli stessi mesi di CLIP è uscito ALIGN {cite}`jia2021scaling`, che addestra
lo stesso schema a due torri (EfficientNet per le immagini, BERT per il testo,
entrambi da zero) su 1,8 miliardi di coppie di immagine e testo alternativo. Le
coppie sono prese dal web con un filtro minimo, basato sulle sole frequenze,
senza i costosi passaggi di pulizia con cui di solito si prepara un archivio di
immagini, e molte di quelle didascalie hanno poco a che fare con la loro
fotografia. La tesi degli autori è che la scala compensi il rumore: ripulire
l'archivio non è necessario perché il metodo funzioni.

## Uno spazio allineato non è uno spazio che capisce

L'allineamento dei due spazi funziona, e permette la ricerca di immagini per
descrizione, la classificazione senza esempi e l'addestramento su dati senza
etichette. Restano però due limiti: uno riguarda la composizione delle frasi,
l'altro il dettaglio delle immagini.

Per vedere il primo, riprendiamo la frase «un gatto nero
che salta sul muro»: un modello contrastivo la abbina senza difficoltà a una
foto in cui ci sono un gatto, qualcosa di nero e un muro. Chiediamogli però di
distinguere «il gatto sotto il tappeto» da «il tappeto sotto il gatto», oppure
«il gatto insegue il cane» da «il cane insegue il gatto». In ciascuna coppia le
due frasi contengono le stesse parole e le due immagini gli stessi oggetti, e
qui il meccanismo mostra il suo limite.

Il fenomeno è stato messo in evidenza da **Winoground**
{cite}`thrush2022winoground`, un insieme di quattrocento esempi costruiti a
mano: ogni esempio contiene due immagini e due didascalie formate dalle stesse
parole in ordine diverso, e il compito è appaiarle correttamente. Le prestazioni
si misurano in tre modi: scegliere la didascalia giusta per ciascuna delle due
immagini, scegliere l'immagine giusta per ciascuna delle due didascalie, e
riuscire in tutte e quattro le scelte insieme, che dà il cosiddetto punteggio
di gruppo (*group score*). Le prime due misure chiedono di indovinare
*entrambe* le volte fra due possibilità, quindi chi tira a caso ottiene il 25%,
un mezzo per un mezzo.

Per la terza misura il valore del caso non è un sedicesimo, come si otterrebbe
moltiplicando le prime due, perché le quattro scelte si basano sugli stessi
quattro punteggi (uno per ciascuna coppia di immagine e didascalia) e
non sono indipendenti.

Il calcolo si fa sugli ordinamenti. Quattro punteggi diversi si possono
disporre in $4! = 24$ ordini, e le quattro scelte riescono solo se le due
coppie giuste occupano i primi due posti, in uno qualsiasi dei due ordini
possibili, e le due sbagliate gli ultimi due, anch'esse in uno dei due ordini.
Gli ordinamenti favorevoli sono $2 \times 2 = 4$ su $24$, un sesto,
il $16{,}7\%$.

Il risultato, pubblicato dagli autori nel 2022, è che nessuno dei modelli
provati fa molto meglio del caso. Sulle due misure più difficili, cioè scegliere
l'immagine giusta e riuscire in tutte e quattro le scelte insieme, i modelli
sono tutti *sotto* il livello del caso, e uno scarto sistematico in quella
direzione indica che qualcosa li spinge verso la risposta
sbagliata.[^wino-colonna] Si tratta della misura di un limite delle famiglie di
modelli di allora, non di una classifica fra prodotti. Nel 2024 i modelli con
un decoder che legge l'immagine, quelli delle sezioni che seguono, sono stati
usati come giudici, con domande sì o no {cite}`lin2024evaluating`: il
punteggio di gruppo sale dal $7{,}8\%$ di CLIPScore con un CLIP ViT-L/14 (il
caso vale $16{,}7\%$) al $29{,}8\%$ di LLaVA-1.5 e al $46{,}0\%$ del modello
degli autori, contro l’$85{,}5\%$ delle persone.

[^wino-colonna]: Sulla prima delle tre misure, quella in cui si sceglie la
    didascalia, alcuni modelli superano il caso, ed è l'unica misura in cui
    succede: nella tabella dello studio quella colonna sembra smentire la
    frase, ma sono le altre due a contare.

Per CLIP e per i modelli addestrati con lo stesso obiettivo, la spiegazione più
diretta sta nell'obiettivo stesso: il modello impara a *distinguere* la propria
didascalia dalle altre del batch, che sono didascalie di immagini prese a caso,
e non a *descrivere* la scena. Winoground, da solo, non basta a dimostrarlo,
perché mette in difficoltà anche modelli addestrati in altro modo, con
l'appaiamento e il mascheramento delle parole.

[Per ridurre la loss, quasi sempre, basta riconoscere quali oggetti compaiono
nella foto]{.pt-matita}. Se le altre didascalie parlano di un tramonto, di una
bicicletta e di una scodella di minestra, riconoscere «gatto» e «muro» permette
già di scegliere la didascalia giusta, e capire *chi sta sopra chi* non porta
alcun vantaggio. La scorciatoia più semplice è quindi trattare la didascalia
come un sacchetto di parole (*bag-of-words*), cioè come un insieme di parole
senza ordine, e l'ottimizzazione la trova, perché nulla nella loss la
penalizza. Le prime informazioni che il modello trascura sono la sintassi, le
relazioni spaziali, il conteggio e la negazione: togliere un «senza» da una
didascalia ne rovescia il significato, ma quasi non la sposta nello spazio.

Yuksekgonul e colleghi {cite}`yuksekgonul2023when` ipotizzano che l'obiettivo
contrastivo sia una causa di questo comportamento, e sostengono l'ipotesi con
un esperimento semplice. Si prendono le didascalie di un archivio, se ne
mescolano le parole e si ripete la ricerca delle immagini: il risultato quasi
non peggiora. Se l'ordine delle parole si può eliminare senza perdere
prestazioni, vuol dire che il compito non lo richiedeva.

Lo stesso lavoro propone anche una correzione: ai negativi del batch si
aggiungono didascalie ottenute scambiando fra loro sintagmi, nomi, aggettivi o
verbi della didascalia giusta, e immagini molto simili a quelle del batch. Con
questo fine-tuning di CLIP su COCO la stessa rete migliora nettamente sui test
di ordine e di relazione (su COCO Order, ad esempio, passa dal 46% all’86%),
segno che buona parte del limite dipendeva da che cosa le si chiedeva di
distinguere. Il risultato, però, va ridimensionato: le didascalie con le parti
scambiate sono spesso frasi sgrammaticate, che un modello di solo testo
riconosce senza guardare l'immagine, e quando la prova si ripete con negativi
scritti correttamente il guadagno si riduce di molto
{cite}`hsieh2023sugarcrepe`.

Gli esempi di Winoground, inoltre, sono scelti a mano perché siano difficili, e
lo sono anche per altre ragioni: alcuni richiedono conoscenza del mondo, altri
sono difficili da interpretare visivamente {cite}`diwan2022why`. Ciò che il
benchmark misura, quindi, è la capacità di mettere insieme i pezzi di una
frase, la **composizionalità** (*compositionality*), più qualcos'altro. Il
fenomeno è solido, mentre la sua quantificazione esatta lo è meno.

Il secondo limite viene dalla forma della rappresentazione. Un'intera immagine
finisce in un solo vettore, addestrato a distinguere una didascalia dalle
altre, e quel vettore conserva soprattutto ciò che serve a questo compito. Il
testo scritto nell'immagine vi arriva solo in parte: CLIP lo legge bene quando
è testo digitale, frequente nei dati di addestramento, e male quando non lo è
(l’88% sulle cifre scritte a mano di MNIST, meno di una regressione logistica
sui pixel {cite}`radford2021learning`). La posizione precisa di ogni oggetto e
il dettaglio fine sono informazioni che l'obiettivo non richiede, e a $224$
pixel spesso non sono nemmeno presenti. Il dettaglio e i documenti sono un
problema a parte, affrontato nella sezione {doc}`Il costo del dettaglio
</VisioneLinguaggio/risoluzione-e-dettaglio>`.

La risposta a entrambi i limiti consiste nel sostituire il prodotto scalare con
un modello di linguaggio che *legge* l'immagine token per token. Per la
composizione, la relazione fra le parole e le regioni dell'immagine non è più
compressa in un solo coseno; per il dettaglio, i token che rappresentano
l'immagine possono essere molti, a un costo calcolato in quella stessa sezione.
La sezione {doc}`Innestare gli occhi </VisioneLinguaggio/innestare-gli-occhi>`
mostra come si innesta un occhio su un modello che sa solo leggere.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un classificatore a elenco chiuso sa riconoscere soltanto le voci del suo
  elenco, e per aggiungerne una servono foto nuove, etichette nuove e un nuovo
  addestramento. Il gioco delle quattro foto e delle quattro didascalie da
  appaiare sostituisce la domanda «che cosa è questo?» con la domanda «quale
  di queste didascalie è la sua?».
- Nessuno deve preparare le risposte: le didascalie accompagnano già le
  immagini del web, e per addestrare CLIP ne sono state raccolte quattrocento
  milioni.
- Il gioco si fa nei due sensi, per righe e per colonne, e si calcola la media.
  Due numeri decidono quanto il gioco è esigente. Il primo è la temperatura,
  che amplifica le differenze fra le somiglianze prima di trasformarle in
  percentuali, tanto più quanto più è piccola. Il secondo è il numero di
  didascalie sbagliate nel mucchio, perché indovinare fra quattro è facile e
  indovinare fra trentamila no.
- Il vantaggio è che, ad addestramento finito, per costruire un classificatore
  bastano tre frasi scritte a mano, e domani una quarta si aggiunge in un
  secondo, senza una sola fotografia. Conta però come si scrive la frase:
  meglio in inglese, la lingua su cui CLIP ha imparato, e meglio la media di
  ottanta frasi che una frase sola. Dove le foto non somigliano a quelle del
  web, o dove bisogna contare, il classificatore scritto a parole è inferiore a
  uno addestrato.
- Nella variante «sì o no» non si chiede più «quale di queste quattro?», ma si
  chiede a ogni casella «voi due andate insieme?»: nessuno deve più radunare
  tutta la riga, e il mucchio enorme smette di essere obbligatorio.
- Immagini e parole finiscono sulla stessa mappa, ma in due quartieri separati.
  Per una foto la didascalia giusta è la più vicina fra tutte le frasi, e
  questo basta a farla scegliere, ma nessuna frase è mai vicina alla foto
  quanto lo è una fotografia qualunque. Con un esaminatore severo come quello
  di CLIP i quartieri restano separati, e la somiglianza fra una foto e una
  frase si confronta soltanto con altre somiglianze fra foto e frasi, mai con
  quella fra due foto.
- Appaiare non equivale a capire: al gioco si vince riconoscendo gli oggetti,
  quindi «il gatto sotto il tappeto» e «il tappeto sotto il gatto» restano
  indistinguibili. Per superare questo limite servono i modelli delle sezioni
  che seguono.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un classificatore chiuso sa riconoscere solo le classi su cui è stato
  addestrato, e per aggiungerne una servono una nuova etichettatura e un nuovo
  addestramento. L'addestramento contrastivo immagine-testo
  {cite}`radford2021learning` sostituisce la domanda «che cosa è» con «quale di
  queste didascalie è la sua».
- La supervisione è naturale: le coppie immagine-didascalia esistono già sul
  web (quattrocento milioni per CLIP, raccolte con circa mezzo milione di
  interrogazioni), nessuno le etichetta e non c'è un elenco di classi da
  riconoscere.
- La loss è una InfoNCE simmetrica {cite}`oord2018representation`: embedding
  normalizzati, matrice $B \times B$ di coseni divisi per la temperatura
  $\tau$, cross-entropy sulle righe e sulle colonne con la diagonale come
  risposta corretta.
- $\tau$ e $B$ fanno parte del metodo, non dell'implementazione. La
  temperatura, che decide quanto la distribuzione è piccata, è appresa, e a
  fine addestramento la scala $1/\tau$ è ferma sul suo tetto, cioè $\tau$ è al
  suo valore minimo, $0{,}01$. I negativi vengono dal batch, quindi un batch
  piccolo rende il compito troppo facile. La memoria della matrice cresce come
  $B^2$, mentre il calcolo resta trascurabile rispetto a quello dei due
  encoder; la normalizzazione di riga obbliga inoltre a un all-gather degli
  embedding fra i dispositivi a ogni passo.
- Nei modelli come CLIP le due modalità occupano due regioni separate dello
  spazio condiviso, il *modality gap* {cite}`liang2022mind`. La loss
  contrastiva ottimizza un ordinamento dentro il batch, e la sovrapposizione
  delle due nuvole non ne fa parte; a temperatura bassa, come in CLIP,
  forzarla a mano fa salire la loss invece di abbassarla. Ne segue che un
  coseno cross-modale non si confronta con un coseno intra-modale.
- La classificazione zero-shot è una conseguenza dell'addestramento, non una
  funzione aggiunta: è una regressione logistica di cui l'encoder di testo
  genera i pesi, a partire da una didascalia per classe. Conta la forma del
  prompt, perché il modello ha imparato su frasi e non su parole isolate, e
  conta la lingua (il CLIP originale è inglese). Il metodo cade sui compiti
  specialistici, astratti o di conteggio. La stessa geometria permette il
  recupero di immagini per descrizione.
- SigLIP {cite}`zhai2023sigmoid` sostituisce la softmax di riga con una
  sigmoide per coppia: non servono più una normalizzazione globale né il raduno
  degli embedding fra le GPU, e l'addestramento dà buoni risultati anche con
  batch piccoli. ALIGN {cite}`jia2021scaling` mostra che il metodo funziona con
  1,8 miliardi di coppie raccolte dal web con un filtro minimo.
- Allineare non equivale a capire: la loss premia il riconoscimento degli
  oggetti e non le relazioni fra loro, e il modello si comporta in buona parte
  come un sacchetto di parole. Winoground {cite}`thrush2022winoground` mette in
  evidenza il fallimento (nel 2022 nessuno dei modelli provati faceva molto
  meglio del caso). L'esperimento delle didascalie con le parole mescolate
  {cite}`yuksekgonul2023when` mostra che la ricerca di immagini non richiede
  l'ordine delle parole; con negativi costruiti scambiando le parti della
  didascalia la stessa rete migliora su quei test, ma in parte grazie a
  scorciatoie del benchmark {cite}`hsieh2023sugarcrepe`. Da questo limite
  nascono le architetture delle sezioni che seguono.
```

`````
