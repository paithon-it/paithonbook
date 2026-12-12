---
titolo_ricerca: "Risoluzione delle immagini nei modelli multimodali"
descrizione: "Perché una piccola immagine non basta per leggere i dettagli e
  come i modelli vedono di più: riquadri, token compressi o niente conversione
  in token."
---
# Il costo del dettaglio

Prendi un giornale e allontanalo dagli occhi. A un metro di distanza riconosci
ancora che è un giornale: distingui le fotografie dal testo, e forse riesci a
leggere il titolo di apertura. A due metri anche il titolo diventa illeggibile,
e della pagina restano quattro rettangoli grigi. L'immagine non è andata
perduta, perché la pagina è ancora tutta davanti a te; è andato perduto il
dettaglio, e con il dettaglio tutto ciò che nella pagina era *scritto* invece
che disegnato.

Nelle sezioni su encoder, connettori e tokenizzatori la risoluzione, cioè il
numero di pixel che entrano nell'encoder, era considerata fissata. Nei sistemi
reali, però, la risoluzione pesa più di molte differenze di architettura: a
parità di token il tipo di connettore conta poco, mentre contano la risoluzione
e il numero di token {cite}`mckinzie2024mm1`. Ogni pixel in più occupa spazio
nel contesto, cioè posizioni della sequenza che vengono sottratte a tutto il
resto.
Il numero delle posizioni cresce con l'area dell'immagine, e quindi con il
quadrato del lato; il numero dei confronti fra ciascuna posizione e tutte le
altre cresce ancora più in fretta.

## Il conto, in due righe

Il meccanismo è quello del Vision Transformer {cite}`dosovitskiy2021image`:
l'immagine si divide in tessere quadrate di lato fisso, le *patch*, e ogni
tessera diventa un elemento della sequenza, cioè un *token*. Contare i token è
quindi aritmetica elementare; le conseguenze di quel numero sul costo
dell'attenzione, invece, non sono altrettanto immediate.

`````{tab} Elementare

Prendiamo un encoder che divide l'immagine in tessere da $14 \times 14$
puntini. In un'immagine da $224 \times 224$ puntini stanno $224 : 14 = 16$
tessere per riga e altrettante per colonna, quindi $16 \times 16 = 256$ tessere
in tutto. Per il modello, cioè, l'immagine è una «frase» di 256 pezzi. Con
tessere da $16 \times 16$ i pezzi sarebbero 196, come nel calcolo fatto sul
Vision Transformer: la lunghezza della «frase» dipende dalla grandezza della
tessera.

Raddoppiamo ora il lato, da $224$ a $448$ puntini. Le tessere diventano
quattro volte tante, da 256 a $32 \times 32 = 1024$, perché a raddoppiare sono
due lati insieme. I confronti
che il modello fa fra ogni tessera e tutte le altre, cioè
l’{doc}`attenzione </Transformers/attenzione>`, diventano invece sedici volte
tanti, perché ci sono quattro volte più tessere e ciascuna va confrontata con
quattro volte più tessere. Raddoppiando ancora il lato, da $448$ a $896$, i
confronti si moltiplicano per altri sedici, e arrivano a duecentocinquantasei
volte il valore di partenza. Questi confronti, tuttavia, sono solo una parte
del lavoro, e diventano la parte prevalente quando le tessere sono migliaia.

[Il primo costo, però, è quello dei posti]{.pt-matita}. Un modello di
linguaggio ha un numero fissato di posti nella sequenza, per esempio 4096, e
1024 tessere ne occupano un quarto; alle parole della domanda e della risposta
restano soltanto i posti liberi. Per questo aumentare la risoluzione non è mai,
da solo, una risposta completa: la si può aumentare, ma sapendo quanti posti si
occupano.

`````

`````{tab} Superiore

Consideriamo un'immagine $H \times W$ e patch di lato $p$. Il numero di token è

$$
N = \left\lfloor \frac{H}{p} \right\rfloor \cdot
    \left\lfloor \frac{W}{p} \right\rfloor,
$$

dove $H$ e $W$ sono l'altezza e la larghezza in pixel e $p$ è il lato della
patch. Con $H = W = 224$ e $p = 14$ si ha $N = 256$; con $H = W = 448$ si ha
$N = 1024$. Ne segue che $N$ è lineare nell’area, e quindi quadratico nel lato.

Il costo dell'attenzione è a sua volta quadratico in $N$: vale $O(N^2 d)$, dove
$d$ è la dimensione del modello, ed è dunque quartico nel lato dell'immagine.
Passando da $224$ a $448$ pixel di lato il costo cresce di
$(1024/256)^2 = 16$ volte; passando da $224$ a $896$, di
$(4096/256)^2 = 256$ volte.

Il termine quadratico, però, va confrontato con il resto del lavoro. Nei FLOP
di un blocco Transformer l'attenzione vale circa $4N^2 d$, mentre le proiezioni
e il feed-forward (con strato nascosto a $4d$ unità) valgono insieme circa
$24 N d^2$. Il termine quadratico supera quello lineare solo per $N > 6d$, cioè
oltre $24\,576$ token in un modello con $d = 4096$; nell'encoder visivo, dove
$d$ vale circa un migliaio, la soglia scende attorno ai seimila token. [Il
primo effetto è dunque il contesto occupato, insieme al tempo di *prefill* e
alla KV cache]{.pt-matita}. La FlashAttention della {doc}`sezione sulle GPU
</GPU/flash-attention>` {cite}`dao2022flashattention` elimina la memoria
$O(N^2)$ ma non il calcolo: consente sequenze più lunghe, ma l'esponente resta
lo stesso.

`````

## Perché duecentoventiquattro pixel non bastano

Non esiste una risoluzione che basti sempre, perché [è il
compito, non l'architettura, a stabilire quanta risoluzione
serve]{.pt-matita}.

Un gatto, ad esempio, si riconosce anche da lontano, perché la sagoma, le
orecchie e la coda sono strutture ampie, che restano visibili anche quando
l'immagine viene ridotta drasticamente; i primi encoder visivi sono stati
costruiti proprio su compiti di questo tipo. La riga di una fattura, invece, da
lontano non si legge. Il numero di un grafico, la voce di una tabella, la
scritta su un cartello, il pulsante di una schermata stanno tutti nella scala
di dettaglio più fine, cioè quella che sparisce per prima quando l'immagine si
riduce.

`````{tab} Elementare

Un foglio A4 è alto 297 millimetri. Se lo si riduce a 224 puntini di altezza,
ogni millimetro di carta diventa tre quarti di puntino
($224 : 297 = 0{,}75$). Una maiuscola stampata in un romanzo è alta circa due
millimetri, e nell'immagine ridotta occupa quindi un puntino e mezzo: troppo
poco per contenere una lettera, che diventa soltanto una macchia grigia.

Lo stesso calcolo si può fare nel verso opposto. Se un millimetro vale tre
quarti di puntino, un puntino vale un millimetro e un terzo, e una tessera del
mosaico, che è larga 14 puntini, copre quasi due centimetri di pagina. In un
solo pezzo il modello riceve quindi un ritaglio di foglio alto quattro o cinque
righe di testo. Chiedergli che cosa c'è scritto è come chiedere a qualcuno di
leggere un libro attraverso un vetro smerigliato.

Se invece la pagina arriva al modello alta 1024 puntini, ogni millimetro vale
tre puntini e mezzo: la maiuscola ne occupa sette, e una tessera copre quattro
millimetri di carta, quanto è alta una riga di testo. Adesso nell'immagine
c'è qualcosa da leggere. In definitiva è stato il compito a
decidere la risoluzione necessaria, e nessun accorgimento di architettura può
rimediare a un fatto semplice: dove non ci sono puntini, non c'è informazione.

`````

`````{tab} Superiore

Misuriamo la risoluzione in pixel per millimetro, e la confrontiamo con la
scala del segnale da leggere. Un A4 alto $297$ mm, ridotto a un lato lungo di
$L$ pixel, ha una risoluzione di $L/297$ px/mm. Una maiuscola di un corpo da
9-10 punti è alta fra $2$ e $2{,}5$ mm, e nella tabella prendiamo l'estremo
inferiore, $2$ mm. Questa scelta non cambia l'esito: anche la maiuscola più
alta, di $2{,}5$ mm, a $224$ pixel resta sotto i due pixel ($1{,}9$), quindi la
conclusione vale anche nel caso più favorevole alla lettura.

| lato lungo | px/mm | maiuscola | una patch da 14 px |
|---|---|---|---|
| $224$ | $0{,}75$ | $1{,}5$ px | $18{,}6$ mm |
| $1024$ | $3{,}45$ | $6{,}9$ px | $4{,}1$ mm |
| $1792$ | $6{,}03$ | $12{,}1$ px | $2{,}3$ mm |
| $3508$ (300 dpi) | $11{,}81$ | $23{,}6$ px | $1{,}2$ mm |

La colonna decisiva è l'ultima, perché dice quanta pagina deve stare dentro *un
solo* token. A $224$ pixel un token rappresenta quasi due centimetri di foglio,
cioè una decina di parole distribuite su quattro o cinque righe. Il limite,
però, non è la capacità del vettore, che contiene centinaia di numeri, ma il
campionamento. Il passo del pixel è $297/224 = 1{,}33$ mm, e il periodo più
fine rappresentabile, pari a due pixel, è di $2{,}65$ mm; i tratti di una
lettera sono invece larghi qualche decimo di millimetro. Nell'immagine ridotta,
quindi, l'informazione che serve a leggere non c'è più. A $1792$ pixel il
periodo minimo scende a $0{,}33$ mm, e un token copre poco più di due
millimetri per lato, cioè un paio di caratteri: la stessa architettura, con lo
stesso encoder, diventa capace di leggere.

I compiti si dispongono quindi lungo una scala, secondo la **frequenza
spaziale** (*spatial frequency*) che richiedono, cioè secondo la finezza del
dettaglio che devono distinguere. Riconoscere una scena sta in basso nella
scala; leggere il testo dentro l'immagine o agire su una schermata stanno in
alto, e nessun aumento di parametri basta a risolverli se l'informazione è già
stata scartata nel ridimensionamento. Non a caso i sistemi pensati per i
documenti alzano la risoluzione nativa dell'encoder in una fase di
addestramento dedicata. Qwen-VL {cite}`bai2023qwenvl`, ad esempio, ha come
encoder un ViT con patch di lato $14$, e ne porta la risoluzione da $224$ a
$448$ nella fase di pre-addestramento multi-compito; la ragione dichiarata è
ridurre l'informazione persa nel sotto-campionamento.

`````

Al problema del dettaglio si danno tre risposte, e nessuna elimina il costo:
ciascuna lo sposta da un'altra parte. Le prime due riguardano quante tessere
arrivano al modello di linguaggio; la terza, che vale per i documenti, riguarda
che cosa della pagina si conserva.

## Prima risposta: tagliare l'immagine a riquadri

La prima risposta è la più semplice, ed è adottata fra l'altro da LLaVA-1.5-HD
{cite}`liu2024improved` e da InternVL {cite}`chen2024far`. Un encoder come
quello di CLIP lavora a una sola risoluzione, quella su cui è stato addestrato,
mentre l'immagine da analizzare è più grande. Invece di rimpicciolire
l'immagine fino alla risoluzione dell'encoder, la si divide in riquadri della
dimensione che l'encoder si aspetta. Ogni riquadro passa nell'encoder
separatamente dagli altri, e i token che ne escono si dispongono tutti nella
stessa sequenza. In coda si aggiunge una miniatura dell'immagine intera, che è
l'unico punto in cui si vede come i riquadri si compongono. Il metodo si chiama
**tiling** (letteralmente «piastrellatura»), e compare anche con i nomi
*AnyRes* (in LLaVA-NeXT) e *dynamic high resolution* (in InternVL).

`````{tab} Elementare

Devi fotografare un quadro grande con una macchina che inquadra soltanto una
piccola porzione alla volta. Scatti allora sei foto ravvicinate, una per ogni
parte del quadro; poi fai un passo indietro e scatti una settima foto che lo
prende tutto, con molto meno dettaglio ma intero. Chi riceve le foto trova il
dettaglio nelle prime sei, e dalla settima capisce come le parti si compongono.

Il vantaggio è che non hai avuto bisogno di una macchina nuova. Il taglio a
riquadri si è diffuso proprio per questo: si può applicare a un encoder già
addestrato, senza modificarlo. C'è poi un secondo vantaggio: un quadro lungo e
basso si copre con una fila di scatti, uno alto e stretto con una colonna, e
nessuno dei due va schiacciato dentro un quadrato.

Il difetto si capisce pensando a una figura dipinta a cavallo fra due parti del
quadro. In nessuna delle sei foto ravvicinate la figura compare intera: mezza
faccia sta in una foto e mezza nell'altra, e chi guarda deve ricomporle senza
essere sicuro che appartengano alla stessa figura. Il taglio, infatti, cade
dove capita e non segue i contorni degli oggetti. Intera, la figura si vede
soltanto nella settima foto, quella con meno dettaglio.

Resta infine il numero delle foto: sono sette invece di una, e anche se la
settima ripete il contenuto delle altre, chi le riceve deve guardarle tutte e
sette. [Il costo si è spostato dalla macchina fotografica alla pila di foto da
guardare]{.pt-matita}.

`````

`````{tab} Superiore

Nella variante documentata da InternVL {cite}`chen2024far` i riquadri misurano
$448 \times 448$ pixel. La griglia si sceglie fra le combinazioni ammesse (da
uno a dodici riquadri in addestramento, fino a quaranta in inferenza),
prendendo quella che distorce meno le proporzioni dell'immagine. La miniatura,
ridotta anch'essa a $448 \times 448$, accompagna sempre i riquadri.

Formalmente, sia $t$ il lato del riquadro, cioè la risoluzione nativa
dell'encoder, e sia $g_h \times g_w$ la griglia che minimizza la distorsione
delle proporzioni originali. L'immagine viene ridimensionata a
$(g_h t) \times (g_w t)$ e divisa in $g_h g_w$ riquadri, a cui si affianca
l'immagine intera ridotta a $t \times t$. Il numero totale di token è quindi
$(g_h g_w + 1) \cdot N_t$, dove $N_t = (t/p)^2$ è il numero di token di un
riquadro.

Dei tre argomenti a favore del tiling, il guadagno computazionale è quello che
viene in mente per primo, ed è anche il meno solido. L'attenzione dell'encoder
è quadratica dentro ogni riquadro e assente fra riquadri diversi, quindi il
costo passa da $O\big((g_h g_w N_t)^2\big)$ a $O(g_h g_w N_t^2)$: da
quadratico diventa lineare nell'area. Asintoticamente il guadagno è reale, e
spiega perché il metodo regge al crescere dell'immagine.

Prendiamo ad esempio un'immagine $896 \times 896$, con $t = 448$ e $p = 14$.
Elaborata in modo monolitico, cioè in un solo passaggio, l'immagine dà $4096$
token e $4096^2 \approx 16{,}8$ milioni di coppie di attenzione; divisa in
riquadri, dà cinque pezzi (quattro riquadri più la miniatura) da $1024$ token
ciascuno, cioè $5 \cdot 1024^2 \approx 5{,}2$ milioni di coppie, $3{,}2$ volte
meno.

Il fattore $3{,}2$, però, conta le coppie di attenzione e non i FLOP
dell'encoder, e a questi valori di $N$ le due grandezze non coincidono. La
soglia $N > 6d$ fra il termine quadratico e quello lineare dice che con $4096$
token e $d$ dell'ordine del migliaio ci troviamo ancora *sotto*: l'attenzione
vale meno della metà del lavoro del blocco. Il tiling riduce quindi la parte
minore del lavoro, e intanto manda nel feed-forward $5120$ token invece di
$4096$, cioè aumenta il lavoro sul termine dominante.

Rifacendo il calcolo per intero con lo stesso conteggio dei FLOP
($24Nd^2 + 4N^2d$ per strato), il lavoro totale si divide per $1{,}24$ a
$d = 768$, per $1{,}14$ a $d = 1024$ e per $1{,}06$ a $d = 1408$. Con l'encoder
di InternVL, largo $d = 3200$, il rapporto si rovescia: a riquadri il lavoro è
l’8,5% in più. Il guadagno immediato va quindi da un quinto a niente, e con un
encoder largo diventa una perdita. (Il rapporto non va letto come una
percentuale: dividere il lavoro per $1{,}24$ vuol dire risparmiarne il 19%, non
il 24%.) Al tempo stesso i token *totali* salgono da $4096$ a $5120$, perché la
miniatura è ridondante per costruzione. [Il costo, in altri termini, si è
spostato, non è sparito]{.pt-matita}: tutti quei token finiscono nella stessa
sequenza del modello di linguaggio, dove l'attenzione torna a essere quadratica
sull'intera sequenza.

Gli argomenti più solidi sono quindi gli altri due, e non riguardano il
calcolo. Il primo è che gli embedding di posizione dell'encoder
restano validi: non occorre interpolarli su una griglia più grande,
un'operazione che degrada le prestazioni e in genere richiede un
riaddestramento. Il secondo è che il sistema resta indifferente alle
proporzioni dell'immagine, perché una schermata panoramica e una pagina
verticale ricevono griglie diverse, invece di essere schiacciate entrambe in un
quadrato.

Entrambi i vantaggi si possono ottenere anche senza tagliare l'immagine, ma a
condizione di riaddestrare l'encoder: lo si addestra a risoluzione nativa,
impacchettando nello stesso batch immagini di forme diverse
{cite}`dehghani2023navit` e usando codifiche di posizione che non hanno una
griglia fissa da interpolare. Qwen2-VL {cite}`wang2024qwen2vl`, ad esempio, usa
la RoPE in due dimensioni, e non ha né riquadri né miniatura. Un'immagine
$224 \times 224$, dopo una fusione $2 \times 2$ dei token (lo stesso
raggruppamento del pixel shuffle della seconda risposta, seguito da un MLP),
occupa $64$ token, più i due segnaposto che la aprono e la chiudono.

Anche i limiti del tiling sono netti. Un oggetto o una riga di testo che
attraversano il taglio finiscono in due passaggi indipendenti dell'encoder, che
non si vedono fra loro; il compito di ricomporli spetta all'attenzione a valle,
che come riferimento globale ha soltanto la miniatura. C'è poi il numero di
token, che cresce con l'area: è il problema affrontato dalla seconda risposta.

`````

## Seconda risposta: comprimere i token

Il tiling moltiplica i token. Una pagina di documento, ad esempio, con la
griglia più fitta che questi sistemi usano in addestramento può richiedere
dodici riquadri, che con la miniatura diventano tredici passaggi dell'encoder.
Poiché
ogni riquadro da $448$ pixel di lato produce $1024$ tessere, nella sequenza ne
finiscono $13 \times 1024 = 13\,312$. A quella lunghezza il termine quadratico
è ancora inferiore a quello lineare ($N < 6d_t$), ma il contesto occupato e la
KV cache hanno un peso notevole: circa $6{,}5$ GiB per richiesta in un modello
da sette miliardi di parametri con attenzione multi-testa.

La seconda risposta riduce il numero delle tessere *dopo* l'encoder e *prima*
del modello di linguaggio: l'encoder guarda l'immagine ad alta risoluzione, ma
il contesto riceve una sequenza più corta. La compressione si può fare in due
modi: con il pooling, che perde informazione subito, oppure con il
**pixel shuffle**, che sposta l'informazione dai posti della sequenza al
contenuto di ciascun posto.

`````{tab} Elementare

Hai quattro barattoli di tempera, uno per colore, ciascuno su un ripiano, e ti
servono tre ripiani liberi.

Il primo modo è versare i quattro colori in un barattolo solo e mescolarli.
Occupi un ripiano invece di quattro, e il colore che ottieni è la media dei
quattro; ma se qualcuno ti chiede «di che colore era il terzo barattolo?», dal
marrone che hai in mano non puoi più ricavarlo. Questo è il pooling: quattro
tessere vicine vengono sostituite dalla loro media. È un'operazione semplice ed
efficace, ma non si può più disfare.

Il secondo modo è prendere una cassetta divisa in quattro e sistemarci i
quattro barattoli, ciascuno nel suo spazio. Anche così occupi un ripiano invece
di quattro, e non hai perso un grammo di colore: l'unica differenza è che la
cassetta pesa quattro volte tanto. Questo è il pixel shuffle (alla lettera
«rimescolamento dei puntini», un nome più oscuro della cosa che indica):
quattro tessere adiacenti diventano un pezzo solo, che contiene tutti e quattro
i loro contenuti, uno di fianco all'altro. [L'informazione si è spostata dai
*posti* al *contenuto di ogni posto*]{.pt-matita}.

Prima di entrare nel modello di linguaggio, però, la cassetta deve stare in un
posto della misura di sempre, perché i posti della sequenza sono tutti uguali,
e adesso in uno solo devono entrare quattro barattoli. Se il posto è
abbastanza capiente ci stanno tutti; se non lo è, qualcosa resta fuori. Il
rimescolamento in sé non perde niente: se qualcosa si perde, si perde nel far
stare la cassetta nel posto. C'è poi una differenza rispetto al barattolo
mescolato: là il marrone si ottiene sempre allo stesso modo, deciso in
partenza, mentre qui a far stare la cassetta nel posto è il proiettore, la
tabella di conversione del connettore, che ha imparato, provando e riprovando,
che cosa conviene tenere.

`````

`````{tab} Superiore

Sia $\mathbf{Z} \in \mathbb{R}^{N \times d_v}$ l'uscita dell'encoder,
riorganizzata sulla griglia $\sqrt{N} \times \sqrt{N} \times d_v$ da cui
proviene. Il pixel shuffle con fattore $r = 2$ è allora la mappa

$$
\mathbb{R}^{\sqrt{N} \times \sqrt{N} \times d_v} \longrightarrow
\mathbb{R}^{\frac{\sqrt{N}}{2} \times \frac{\sqrt{N}}{2} \times 4 d_v},
$$

che raggruppa ogni blocco $2 \times 2$ di posizioni adiacenti e ne concatena i
quattro vettori lungo la dimensione dei canali. Il numero di token scende a
$N/4$, e la dimensione di ciascuno sale a $4 d_v$: [la mappa è una
permutazione degli elementi del tensore, quindi è biiettiva, e la quantità di
informazione non cambia]{.pt-matita}. Il nome viene dalla super-risoluzione,
dove l'operazione si usa nel verso opposto. In PyTorch le due direzioni sono
`nn.PixelShuffle` e `nn.PixelUnshuffle`; qui serve la seconda, applicata dopo
aver riportato la sequenza di token in forma di griglia, con i canali per
primi. Con i numeri usati finora, i $1024$ token di un riquadro
$448 \times 448$ diventano $256$. È la scelta di InternVL {cite}`chen2024far`,
dove un riquadro da $448 \times 448$ vale 256 token: una pagina in griglia
$3 \times 4$ più la miniatura passa così da $13\,312$ a $13 \cdot 256 = 3328$
token.

Il confronto con il pooling medio sullo stesso blocco $2 \times 2$ è immediato.
Il pooling è la mappa lineare $\mathbb{R}^{4 d_v} \to \mathbb{R}^{d_v}$,
$(\mathbf{z}_1, \mathbf{z}_2, \mathbf{z}_3, \mathbf{z}_4) \mapsto
\frac{1}{4}\sum_i \mathbf{z}_i$, il cui nucleo ha dimensione $3 d_v$. Tre
quarti dei gradi di libertà vanno quindi a zero in modo irrecuperabile, e con
essi ogni differenza *fra* le quattro patch, cioè proprio il segnale ad alta
frequenza spaziale da cui dipende la lettura del testo. Il pixel shuffle, al
contrario, ha nucleo banale.

La compressione, però, si è soltanto spostata sul proiettore, che deve
comunque portare i vettori di dimensione $4 d_v$ nella dimensione $d_t$ del
modello di linguaggio. Se $d_t < 4 d_v$, il vero collo di bottiglia è quella
matrice, con una differenza sostanziale rispetto al pooling: la riduzione è
appresa invece che imposta a priori. Resta il fatto che ogni token deve
rappresentare una porzione di pagina quattro volte più grande con la stessa
capacità; il compromesso è favorevole, ma non è privo di costi.

`````

Le due risposte si possono combinare. Il tiling permette di guardare
l'immagine ad alta risoluzione un riquadro alla volta, senza sovraccaricare
l'encoder; la compressione consegna al modello di linguaggio una versione più
compatta di quei riquadri, senza saturare il contesto.

## Terza risposta: non convertire affatto

Il problema del dettaglio è particolarmente evidente in una famiglia di
compiti: la lettura dei documenti. Per decenni l'unica strada praticabile è
stata una catena di passaggi. La pagina andava a un sistema di
**riconoscimento ottico dei caratteri** (*optical character recognition*, OCR),
e il testo che ne usciva passava a chi doveva elaborarlo, che oggi è un modello
di linguaggio. [Ogni anello della catena è una conversione, e ogni conversione
decide qualcosa al posto di chi verrà dopo]{.pt-matita}. La terza risposta
riguarda quindi che cosa della pagina si conserva, più che quante tessere
entrano nel modello: invece di convertire la pagina in testo, la si tiene come
immagine.

`````{tab} Elementare

Un archivio ha due modi di conservare le pagine: fotocopiarle o farle ribattere
a macchina.

La trascrizione è molto comoda, perché poi si può cercare per parola. Chi
ribatteva le pagine, però, ha dovuto prendere delle decisioni. In che ordine si
leggono due colonne affiancate? Dove finisce una cella della tabella? E come si
ribatte un grafico, che non è fatto di parole? Di solito non si ribatte
affatto: il grafico sparisce, e con lui il numero stampato accanto a una delle
sue colonne, che nessuno saprebbe più a quale colonna attribuire. Sono
decisioni prese al buio, senza sapere quale domanda arriverà, e prese una volta
per tutte: chi legge la trascrizione non ha più l'originale, e se il
dattilografo ha battuto 8 dove c'era 3, quel 3 non si recupera.

La fotocopia, invece, non decide niente: conserva la pagina com'è, con le
colonne al loro posto e il timbro storto in fondo. Per anni non è stata
un'alternativa, perché una macchina sapeva cercare soltanto fra le parole, e in
una fotocopia non ci sono parole in cui cercare. Un modello che *vede* elimina
l'obbligo di ribattere. Il costo ricade allora sull'archivio, perché una pagina
fotocopiata occupa lo spazio di qualche pagina ribattuta.

`````

`````{tab} Superiore

Le perdite della catena OCR sono strutturali, e non dipendono da difetti di
implementazione. L'estrazione, infatti, linearizza un oggetto bidimensionale.
La posizione in pagina è informazione semantica (una cifra in fondo a destra di
una fattura non è una cifra qualsiasi), ma nel testo estratto diventa al più
una coordinata in un file separato. L'ordine di lettura su più colonne è una
scelta euristica, e la struttura di una tabella va ricostruita dagli
allineamenti delle *bounding box*. Grafici, firme e caselle barrate non hanno
una rappresentazione nel testo estratto, e vanno perduti. Gli errori, inoltre,
si sommano lungo la catena, perché il modello a valle non può correggere quelli
dell'OCR: non vede più l'originale.

Un VLM che riceve la pagina come immagine evita l'intera catena: legge il testo
*e* la sua disposizione nello stesso passaggio, e l'unica conversione che
applica è la patchificazione, che almeno conserva la geometria. Lo svantaggio
sta nel numero di token: una pagina a risoluzione leggibile corrisponde ad
alcune migliaia di token, mentre la sua trascrizione ne conta circa mille.

`````

La stessa idea si estende alla ricerca nei documenti. La RAG di
{doc}`«Cercare per rispondere» </Transformers/rag>` (cercare in un archivio i
passaggi che servono e passarli al modello insieme alla domanda) si basa su un
indice di embedding costruito dal testo dei documenti, e la sezione
{doc}`RAG avanzato </Agenti/rag-avanzato>` ne descriverà i perfezionamenti. Nel
recupero da
immagini cambia una cosa sola, ma a monte di tutto il resto: che cosa si
indicizza. Di solito si indicizza il testo estratto, e così l'indice eredita
ogni decisione dell'OCR prima ancora che sia stata formulata una domanda.
L'alternativa è indicizzare la pagina come immagine, senza trascriverla: è la
strada del recupero *vision-native*, sull'esempio di ColPali
{cite}`faysse2025colpali`.

`````{tab} Elementare

Per cercare in un archivio non si fruga fra i documenti: si cerca in un indice,
come quello in fondo a un libro, e ciò che non è finito nell'indice, per la
ricerca, non esiste. Di solito nell'indice finiscono le pagine ribattute. L'idea
nuova è semplice: invece di trascrivere ogni pagina dell'archivio
per poterla cercare, si fa guardare ogni pagina a un modello che vede, si
conservano i numeri che ne escono, e si cerca fra quelli. Anche la domanda
viene trasformata in numeri. Poiché nessuno ha trascritto niente, nessuno ha
dovuto decidere in che ordine leggere le colonne o che cosa fare del grafico:
la decisione arriva insieme alla domanda, cioè nel momento giusto.

Di ogni pagina, in particolare, non si conserva una sola fila di numeri che la
riassume, ma una fila per ogni tessera del mosaico: mille riassunti minuscoli
invece di uno grande. In questo modo ogni parola della domanda può cercare il
pezzo di pagina che le somiglia di più, e i voti che ciascuna parola assegna al
suo pezzo migliore si sommano. Vince la pagina in cui tutte le parole della
domanda hanno trovato qualcosa che le riguarda. Lo svantaggio è che l'archivio
occupa molto più spazio, perché non si è scartato niente.

Si perde, però, la possibilità di cercare un codice esatto. «Errore E-52», un
numero di protocollo, l'IBAN di un conto in banca vanno trovati alla lettera,
altrimenti non servono a niente, mentre una ricerca per somiglianza restituisce
risultati simili, non identici. Per questi casi il vecchio elenco di parole
resta imbattibile, quindi si tengono entrambi gli archivi invece di sostituirne
uno con l'altro.

`````

`````{tab} Superiore

Il meccanismo combina due componenti. La prima è un VLM intero, usato come
indicizzatore: la pagina viene patchificata, il modello di linguaggio
contestualizza i token visivi, e ogni vettore in uscita viene proiettato in una
dimensione bassa. La pagina diventa così una matrice
$\mathbf{D} \in \mathbb{R}^{n_d \times k}$, con $n_d$ dell'ordine del migliaio
di patch e $k$ dell'ordine del centinaio. ColPali si basa su un VLM da tre
miliardi di parametri che guarda la pagina a $448 \times 448$, una risoluzione
più bassa di quella che, secondo la tabella delle maiuscole, serve a leggere il
corpo del testo.

La seconda è l’**interazione tardiva** (*late interaction*) di ColBERT
{cite}`khattab2020colbert`, che la sezione
{doc}`RAG avanzato </Agenti/rag-avanzato>` svilupperà in versione testuale.
Qui «tardiva» ha un senso diverso da quello della fusione tardiva: invece di
comprimere la pagina in un vettore solo, si conservano tutti i vettori, e il
punteggio si compone soltanto alla fine, dopo averli calcolati tutti. Se anche
la domanda viene ridotta a una matrice, con una riga per token,
$\mathbf{Q} \in \mathbb{R}^{n_q \times k}$, il punteggio è

$$
s(\mathbf{Q}, \mathbf{D}) = \sum_{i=1}^{n_q} \; \max_{1 \le j \le n_d}
\; \mathbf{q}_i^{\top} \mathbf{d}_j,
$$

dove $\mathbf{q}_i$ è l’embedding dell’$i$-esimo token della domanda e
$\mathbf{d}_j$ quello della $j$-esima patch della pagina, cioè la riga $j$ di
$\mathbf{D}$. Rispetto al caso testuale, la differenza sta tutta nel secondo
indice: il massimo non corre più sui token di un passaggio trascritto, ma sulle
regioni dell'immagine. Ogni token della domanda si associa così alla zona di
pagina che gli corrisponde, che sia una parola, una cella di tabella o
l'etichetta di un asse.

Il modello si addestra con una perdita contrastiva calcolata sul batch, che
contrappone il punteggio della pagina giusta a quello del negativo con il
punteggio più alto: $\mathcal{L} = \frac{1}{b}\sum_{m=1}^{b}
\operatorname{softplus}\big(s^-_m - s^+_m\big)$, dove $b$ è il numero di coppie
domanda-pagina del batch, $s^+_m = s(\mathbf{Q}_m, \mathbf{D}_m)$ e $s^-_m =
\max_{l \neq m} s(\mathbf{Q}_m, \mathbf{D}_l)$. Non è quindi la InfoNCE della
sezione sull'allineamento, che usa tutti i negativi, ma la sua variante che usa
soltanto il negativo più difficile.

L'obiezione principale riguarda lo spazio occupato. Un indice multi-vettore
conserva $n_d \cdot k$ numeri per pagina invece di $k$: con $n_d \approx 1024$
e $k = 128$ in mezza precisione si arriva a $1024 \cdot 128 \cdot 2 \approx 262$
KB per pagina, contro un paio di centinaia di byte per un embedding singolo. Su
un milione di pagine l'indice occupa centinaia di gigabyte, e la ricerca
richiede strutture approssimate, progettate apposta per l'interazione tardiva.

Si perde inoltre il confronto letterale, un limite da cui la sezione sulla RAG
aveva già messo in guardia. Nella ricerca per codice esatto («errore E-52», un
numero di protocollo, un IBAN) l'indice invertito resta imbattibile, perché lì
il significato *è* la stringa stessa. Il rimedio è quello consueto: affiancare
i due indici invece di sostituirne uno con l'altro.

`````

## Il conto, in poche righe

I calcoli sui token, sul tiling e sul pixel shuffle si scrivono in poche righe
di codice eseguibile. La prima funzione conta i token; la seconda simula il
tiling, con la miniatura e con l'eventuale riduzione del pixel shuffle.

```python
import numpy as np

PATCH = 14  # lato della patch dell'encoder, in pixel

def token(lato, patch=PATCH):
    """Token di un ViT su un'immagine quadrata: una patch, un token."""
    return (lato // patch) ** 2

def a_riquadri(lato, riquadro=448, riduzione=1):
    """Tiling: riquadri alla risoluzione nativa piu' una miniatura dell'intera
    immagine. Restituisce (pezzi, token totali, coppie viste dall'encoder).

    Vale per immagini quadrate con lato multiplo del riquadro: la griglia
    rettangolare g_h x g_w del testo si ottiene sostituendo (lato // riquadro)**2
    con g_h * g_w."""
    pezzi = (lato // riquadro) ** 2 + 1                # +1: la miniatura
    per_pezzo = token(riquadro) // riduzione
    return pezzi, pezzi * per_pezzo, pezzi * per_pezzo ** 2

lati = np.array([224, 448, 896])
n = np.array([token(l) for l in lati])

print(f"{'immagine':>13} {'token':>7} {'x token':>9} {'x attenzione':>13}")
for lato, t in zip(lati, n):
    print(f"{lato:>5} x {lato:<5} {t:>7} {t / n[0]:>8.0f}x {(t / n[0]) ** 2:>12.0f}x")

lato = 896
pezzi, tot, coppie = a_riquadri(lato)
_, tot_ps, _ = a_riquadri(lato, riduzione=4)  # riduzione=4: pixel shuffle 2x2

print(f"\n{lato} x {lato} in riquadri da 448:")
print(f"  monolitica    {token(lato):>5} token   {token(lato) ** 2:>9} coppie nell'encoder")
print(f"  a riquadri    {tot:>5} token   {coppie:>9} coppie  ({pezzi} pezzi)")
print(f"  l'encoder confronta {token(lato) ** 2 / coppie:.1f} volte meno coppie")
print(f"  con pixel shuffle al modello di linguaggio arrivano {tot_ps} token")

# il lavoro dell'encoder per strato: 24 N d^2 (proiezioni e FFN) + 4 N^2 d
def lavoro(N, d):
    return 24 * N * d**2 + 4 * N**2 * d

print()
for d in (768, 1024, 1408, 3200):
    rapporto = lavoro(4096, d) / (5 * lavoro(1024, d))
    print(f"  d = {d:>4}: lavoro monolitico / a riquadri = {rapporto:.2f}")
```

```text
     immagine   token   x token  x attenzione
  224 x 224       256        1x            1x
  448 x 448      1024        4x           16x
  896 x 896      4096       16x          256x

896 x 896 in riquadri da 448:
  monolitica     4096 token    16777216 coppie nell'encoder
  a riquadri     5120 token     5242880 coppie  (5 pezzi)
  l'encoder confronta 3.2 volte meno coppie
  con pixel shuffle al modello di linguaggio arrivano 1280 token

  d =  768: lavoro monolitico / a riquadri = 1.24
  d = 1024: lavoro monolitico / a riquadri = 1.14
  d = 1408: lavoro monolitico / a riquadri = 1.06
  d = 3200: lavoro monolitico / a riquadri = 0.92
```

Le tre righe della tabella mostrano la crescita quadratica: a ogni raddoppio
del lato i token diventano quattro volte tanti e le coppie sedici volte tante.
Le quattro righe sotto «896 x 896» riguardano il taglio a riquadri e il pixel
shuffle. Con il taglio l'encoder confronta $3{,}2$ volte meno coppie, ma i
token aumentano di mille: sono quelli della miniatura, che ripete ciò che i
riquadri hanno già visto.

Quel fattore $3{,}2$, però, non è un risparmio di lavoro. I confronti fra
tessere sono solo una parte del lavoro dell'encoder; la parte che si svolge
tessera per tessera cresce con il numero delle tessere, e quindi aumenta con i
mille token in più. Mettendo insieme i due calcoli, le ultime quattro righe
mostrano che il risparmio effettivo va da un quinto a niente, e che con un
encoder molto largo, come quello di InternVL ($d = 3200$), diventa un costo
aggiuntivo.

Il pixel shuffle, da parte sua, riduce i $5120$ token che arrivano al modello
di linguaggio a $1280$, meno di un terzo dei $4096$ dell'immagine intera non
tagliata. Nessuna delle due tecniche, però, cambia ciò che mostrano le tre
righe della tabella: la crescita quadratica rimane.

## La risoluzione si decide guardando il mestiere

Per capire se un sistema saprà leggere una bolletta, il numero che conta, più
del tipo di connettore, è quanti pixel gli si danno da guardare, e questo
numero si sceglie in base a ciò che il modello dovrà leggere. La risoluzione è
quindi un iperparametro di progetto, da fissare sapendo a che cosa servirà il
prodotto finito.

[Ognuna delle tre risposte sposta il costo altrove]{.pt-matita}. Il tiling lo
toglie all'encoder e lo trasferisce al contesto, dove diventa lunghezza della
sequenza. La compressione lo toglie al contesto e lo trasferisce ai singoli
token, dove diventa capacità, cioè quanta pagina deve rappresentare ogni
vettore. Le due tecniche si possono combinare, come in InternVL.

Il recupero *vision-native* risponde a un problema vicino ma diverso, cioè
alle perdite dovute alle conversioni della catena di estrazione. Sposta il
costo nell'indice, dove diventa spazio su disco, e lavora a una risoluzione più
bassa di quella che serve per leggere il corpo del testo. Chi progetta un
sistema sceglie dove collocare il costo, e la scelta dipende dal compito.

Tutti questi accorgimenti servono a far arrivare al modello abbastanza
dettaglio. Resta però un'ultima domanda: un modello che riceve qualche migliaio
di token d'immagine li sta davvero *guardando*? È il tema della
{doc}`sezione sull'allucinazione visiva
</VisioneLinguaggio/vedere-quel-che-non-ce>`, e la risposta non è confortante.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il calcolo è una divisione: quante tessere da 14 puntini stanno nella foto.
  A $224 \times 224$ le tessere sono 256, a $448 \times 448$ sono 1024, cioè
  quattro volte tante, perché l'area è quadruplicata. I confronti fra le
  tessere, invece, crescono come il quadrato del numero di tessere: raddoppiare
  il lato della foto moltiplica per sedici il lavoro di confrontare ogni
  tessera con tutte le altre, e questo lavoro diventa la parte principale
  quando le tessere sono migliaia. Prima ancora dei confronti, però, il costo
  riguarda i posti occupati nella sequenza.
- È il compito a decidere quanta risoluzione serve. Un gatto si riconosce
  anche da lontano; su un foglio A4 ridotto a 224 puntini, invece, una
  maiuscola ne occupa uno e mezzo, e una tessera copre due centimetri di
  pagina, cioè una decina di parole su quattro o cinque righe in un solo
  pezzo. Dove non ci sono puntini non c'è informazione, e nessun accorgimento
  la può ricostruire.
- Il taglio a riquadri è come scattare sei foto ravvicinate più una settima che
  prende tutto il quadro. Si può applicare a un encoder già addestrato senza
  modificarlo, ma una figura a cavallo di due parti viene spezzata, e l'unico
  posto in cui si vede intera è la settima foto, quella sfocata.
- I barattoli di tempera: versarne quattro in uno solo libera i ripiani, ma
  dei quattro colori resta soltanto un marrone (è il *pooling*); sistemarli in
  una cassetta divisa in quattro libera gli stessi ripiani senza mescolare
  niente (è il *pixel shuffle*). La cassetta, però, deve stare in un posto
  della misura di sempre: se qualcosa si perde, si perde nel farcela stare.
- Per i documenti, la fotocopia al posto della trascrizione: chi ribatte
  decide in che ordine si leggono le colonne e che cosa fare delle tabelle e
  dei grafici, e lo decide prima di sapere quale domanda arriverà. Un modello
  che vede la pagina elimina l'obbligo di ribattere, e permette perfino di
  cercare fra le fotocopie invece che fra le trascrizioni. In cambio l'archivio
  diventa molto più grande, e il vecchio elenco di parole va tenuto accanto,
  perché un codice esatto o si trova alla lettera o non serve a niente.
- Nessuna delle tre risposte elimina il costo: ciascuna lo sposta. Le prime
  due, che si usano anche insieme, lo trasformano in posti occupati o in
  quantità di pagina che deve stare dentro ogni tessera; la terza, per i
  documenti, lo trasforma in spazio su disco, e guarda le pagine più da lontano
  di quanto servirebbe per leggerle parola per parola.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il numero di token si calcola con l'aritmetica:
  $N = \lfloor H/p \rfloor \cdot \lfloor W/p \rfloor$. Con patch
  $14 \times 14$, un'immagine $224 \times 224$ dà 256 token e una
  $448 \times 448$ ne dà 1024. I token crescono con l’area, e il costo
  dell'attenzione con il quadrato dei token: raddoppiare il lato moltiplica per
  sedici il costo dell'attenzione.
- La risoluzione necessaria è stabilita dal compito, non dall'architettura. Un
  gatto si riconosce a $224$ pixel; su un A4 ridotto a $224$ pixel, invece, una
  maiuscola occupa un pixel e mezzo, e una patch copre quasi due centimetri di
  pagina. Documenti, grafici, schermate e testo dentro l'immagine richiedono
  alte frequenze spaziali.
- Il tiling divide l'immagine in riquadri alla risoluzione nativa
  dell'encoder e aggiunge una miniatura per il contesto globale: l'attenzione
  dell'encoder diventa lineare nell'area, e non serve un encoder addestrato a
  risoluzioni più alte {cite}`liu2024improved`. Il guadagno immediato, però,
  non va sopravvalutato: a $4096$ token le coppie di attenzione calano di
  $3{,}2$ volte, ma i FLOP calano al più di un quinto, e con un encoder largo
  aumentano, perché a quei valori domina il feed-forward. Gli argomenti solidi
  sono due: gli embedding di posizione restano validi, e il sistema è
  indifferente alle proporzioni. D'altra parte, un oggetto a cavallo di due
  riquadri viene spezzato, e la miniatura è l'unico posto in cui l'insieme
  resta visibile.
- Il pixel shuffle divide per quattro il numero di token concatenando quattro
  patch adiacenti lungo i canali. È una permutazione, quindi da sola non scarta
  niente, e sposta l'informazione dai posti della sequenza al contenuto di ogni
  posto. Il collo di bottiglia passa al proiettore, che deve portare $4 d_v$ in
  $d_t$: dove $d_t < 4 d_v$ è quella matrice a decidere che cosa passa, con la
  differenza che la sua scelta è appresa. Il pooling medio sullo stesso blocco
  ha invece nucleo di dimensione $3 d_v$, e cancella le differenze fra patch
  vicine, cioè il dettaglio fine.
- Nei documenti la catena OCR-testo-modello decide l'ordine di lettura, la
  struttura delle tabelle e la sorte dei grafici prima di conoscere la
  domanda. Un VLM legge la pagina come immagine ed evita la catena. Il
  recupero *vision-native* {cite}`faysse2025colpali` indicizza le patch
  visive della pagina e le confronta con la domanda mediante l'interazione
  tardiva; gli svantaggi sono un indice molto più grande e la perdita del
  confronto letterale su codici e sigle.
- Nessuna delle tre risposte elimina il costo. Il tiling lo sposta
  dall'encoder al contesto, la compressione sulla capacità dei singoli token, e
  le due tecniche si combinano (InternVL {cite}`chen2024far`). Il recupero
  visivo risponde alle perdite dovute alle conversioni della catena OCR: sposta
  il costo sull'indice, e guarda la pagina a una risoluzione più bassa di
  quella che serve a leggerne il corpo del testo. La risoluzione, in
  definitiva, è un iperparametro di progetto.
```

`````
