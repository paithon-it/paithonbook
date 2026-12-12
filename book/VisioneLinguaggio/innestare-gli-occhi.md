---
titolo_ricerca: "Connettore visione-linguaggio: innestare gli occhi"
descrizione: "Come si collega un encoder visivo a un modello linguistico
  addestrato: che cosa fa il connettore, le soluzioni possibili e i due tempi
  dell'addestramento."
---
# Il connettore: il pezzo più piccolo che si può addestrare

Chi innesta una vite non parte da una pianta nuova. Prende un ceppo già
radicato, scelto perché si adatta a quel terreno e resiste ai suoi parassiti, e
vi salda sopra un rametto di un'altra pianta, quella che dà l'uva desiderata. Le
due parti vengono da piante diverse, e ciascuna conserva le proprie
caratteristiche. Il lavoro del vivaista sta tutto nella saldatura, che di solito
è il più piccolo dei tre elementi ed è l'unico che realizza lui.

Un modello che vede e parla si può costruire allo stesso modo. Il ceppo è il
modello di linguaggio, già addestrato e capace di parlare; il rametto è
l'encoder visivo, che fornisce la vista; la saldatura è il componente che sta
fra i due, il connettore. Fra i modi di realizzare questa saldatura che sono
stati provati si è diffuso soprattutto il più semplice, e non il più ingegnoso.

## La domanda che genera l'architettura

Esistono già due tipi di componenti che funzionano bene, ciascuno nel proprio
campo. Gli encoder visivi, come il Vision Transformer
{cite}`dosovitskiy2021image` o la torre delle immagini di un modello contrastivo
come CLIP {cite}`radford2021learning`, trasformano una fotografia in una griglia
di vettori, uno per patch, che ne codifica il contenuto. Ai connettori servono
proprio queste feature delle singole patch, prese in genere dal penultimo
strato, e non il solo vettore finale con cui CLIP confronta l'immagine con le
didascalie.

I modelli di linguaggio, invece, scrivono testo, seguono un'istruzione e
costruiscono un ragionamento. Nessuno dei due tipi sa svolgere il compito
dell'altro, e nessuno dei due è economico da addestrare: dietro ciascuno ci sono
mesi di calcolo su cluster di GPU.

La soluzione più diretta sarebbe addestrare da zero un unico modello che veda e
parli, ma richiederebbe risorse che quasi nessuno possiede. Ci si pone allora
una domanda diversa:

> qual è il pezzo più piccolo che si può addestrare perché quei due modelli
> comincino a parlarsi?

Il costo non è l'unica ragione per lasciare fermi i pesi che esistono già. Un
modello di linguaggio riaddestrato su qualche milione di didascalie perde una
parte delle capacità che aveva sul testo puro, perché impara la competenza nuova
cancellandone una vecchia. Il fenomeno è la dimenticanza catastrofica, già
incontrata nella {doc}`sezione sui modelli multilingua
</Transformers/multilingua>`. [Congelare i pesi, oltre al risparmio, dà quindi
una garanzia: il comportamento che si vuole conservare non va
perso]{.pt-matita}.

## Che cosa deve fare, di preciso, il connettore

Il componente che sta fra i due modelli si chiama **connettore** (*connector*),
e deve svolgere due compiti insieme.

Il primo compito è il cambio di spazio. Il modello di linguaggio lavora su
vettori di $\mathbb{R}^{d_t}$, le righe della sua matrice di embedding, mentre
l'encoder visivo produce vettori di $\mathbb{R}^{d_v}$, e in genere $d_v$ è
diverso da $d_t$. I due spazi, poi, sono stati appresi separatamente, e
nessuna coordinata dell'uno corrisponde a una coordinata dell'altro.

Il secondo compito è decidere quanti vettori consegnare al modello di
linguaggio. Ogni vettore occupa una posizione nella sequenza, come una parola, e
ogni posizione richiede calcolo e memoria.

`````{tab} Elementare

Il connettore è l'interprete descritto nella {doc}`pagina di apertura
</VisioneLinguaggio/overview>`. Un modello di linguaggio, al suo interno, non
riceve parole: riceve liste di numeri, tutte della stessa lunghezza, che prende
da una tabella in cui a ogni parola corrisponde la sua lista. Anche l'encoder
visivo produce liste di numeri, ma hanno un'altra lunghezza e seguono un'altra
convenzione. È come un menu scritto in una lingua straniera: i piatti ci sono
tutti, ma nessuna parola coincide con quelle che conosci. Il primo compito del
connettore è tradurre. Il secondo è decidere quante liste consegnare, e per
capire quanto pesi questa scelta servono dei numeri concreti.

Un encoder molto usato lavora su immagini da $336 \times 336$ puntini e le
divide in tessere da $14 \times 14$. Dato che $336 : 14 = 24$, le tessere sono
24 per riga e 24 per colonna, cioè $24 \times 24 = 576$ in tutto, e quindi le
liste di numeri sono 576. Ora allega quell'immagine a una domanda di venti
parole. La sequenza che entra nel modello di linguaggio è fatta di 596 token, e
576 su 596 vengono dall'immagine: il 97%. La tua domanda diventa così una parte
minima di un contesto quasi tutto occupato dalla foto.

L'attenzione è il meccanismo con cui ogni token si confronta con tutti gli
altri, e il suo costo cresce con il quadrato della lunghezza della sequenza: se
i token raddoppiano, le coppie da confrontare quadruplicano. È il calcolo svolto
nella {doc}`sezione sul meccanismo di attenzione </Transformers/attenzione>`.

Se al posto di 576 tessere se ne consegnassero 32, un numero che alcuni modelli
reali adottano, la sequenza scenderebbe da 596 a 52 token e diventerebbe undici
volte e mezzo più corta. Poiché i confronti crescono con il quadrato della
lunghezza, diminuirebbero di undici e mezzo per undici e mezzo: circa
centotrenta volte.

Vale però la regola vista nella {doc}`pagina di apertura
</VisioneLinguaggio/overview>`: i confronti sono soltanto una parte del lavoro.
Dopo il confronto con gli altri, ogni token attraversa da solo una lunga catena
di calcoli, il cui costo cresce in proporzione al numero dei token. In un
modello di linguaggio grande, con seicento token, questa parte del lavoro
richiede una quarantina di volte più calcolo dei confronti.

[Il calcolo complessivo diminuisce quindi di undici volte e mezzo, non di
centotrenta]{.pt-matita}. La parte che cresce con il quadrato diventerebbe la
più pesante soltanto con decine di migliaia di token.

Il numero di tessere conta comunque quanto la traduzione. Ogni tessera occupa
infatti un posto nel contesto, e i posti sono limitati. Anche mentre scrive la
risposta, parola dopo parola, il modello tiene il taccuino già incontrato
studiando i Transformer, con due righe per ogni token che ha letto: 576 tessere
sono 576 coppie di righe in più. D'altra parte, comprimendo si risparmia, ma si
scarta una parte dell'informazione contenuta nell'immagine.

`````

`````{tab} Superiore

Sia $\mathbf{Z} \in \mathbb{R}^{N \times d_v}$ l'uscita dell'encoder, dove $N$ è
il numero di patch e $d_v$ la dimensione delle feature. Il modello di linguaggio
riceve invece sequenze di vettori in $\mathbb{R}^{d_t}$, dove $d_t$ è la
dimensione dei suoi embedding. Un connettore è una funzione appresa

$$
g_\theta : \mathbb{R}^{N \times d_v} \longrightarrow \mathbb{R}^{M \times d_t},
$$

dove $\theta$ sono i suoi parametri, gli unici che si aggiornano nella
configurazione di base, e $M$ è il numero di vettori consegnati al modello di
linguaggio. I gradi di libertà sono quindi due: la mappa, che riallinea la
geometria dei due spazi, e il fattore di compressione $N/M$.

Il secondo grado di libertà incide direttamente sul costo. Se il prompt
testuale ha $T$ token, il costo dell'attenzione per strato è
$O\big((M+T)^2 d_t\big)$, e la memoria della
{doc}`KV cache </Transformers/attenzione-in-pratica>` cresce linearmente in
$M+T$, per ogni strato e per ogni testa. Ad esempio, con $N = 576$ e $T = 20$,
passare da $M = 32$ a $M = N$ moltiplica il termine quadratico per
$(596/52)^2 \approx 131$.

Si noti però che [quel $131$ non è il rapporto fra i due costi
complessivi]{.pt-matita}. Con $M + T \approx 600$ e $d_t = 4096$ il termine
quadratico vale il $2{,}4\%$ del costo del blocco: lo si ricava confrontando
$4(M+T)^2 d_t$ con $24 (M+T) d_t^2$, il calcolo che la {doc}`sezione sulla
risoluzione </VisioneLinguaggio/risoluzione-e-dettaglio>` svolge per esteso. Ne
segue che i FLOP totali per strato scendono di $11{,}7$ volte, poco più di
quanto si accorcia la sequenza ($596/52 \approx 11{,}5$).

A queste lunghezze, quindi, contano soprattutto il contesto occupato e la KV
cache, che crescono linearmente. Consideriamo un modello da sette miliardi di
parametri con attenzione multi-testa (32 strati, $d_t = 4096$, mezza
precisione). In questo modello un token occupa $2 \cdot 32 \cdot 4096 \cdot 2$
byte, cioè $0{,}5$ MiB, e 596 token occupano circa 300 MiB per richiesta, contro
i 26 MiB di 52 token. Con l'attenzione a gruppi di query questi valori si
dividono per il rapporto fra il numero delle teste di query e quello delle teste
di chiave e valore. Per questo la compressione, quando è possibile, rende
praticabile allegare un'immagine a ogni richiesta.

`````

## Tre risposte, dalla più elaborata alla più povera

Tre soluzioni hanno avuto un'influenza duratura. Le presentiamo in ordine di
complessità decrescente, che per questi sistemi coincide con l'ordine di
pubblicazione: Flamingo nel 2022, BLIP-2 e LLaVA nel 2023. L'idea della
proiezione semplice, però, è più vecchia di tutti e tre. Un **prefisso visivo**,
cioè una serie di vettori d'immagine ottenuti con una proiezione lineare e messi
davanti al testo in ingresso a un modello di linguaggio congelato, esisteva già
nel 2021 {cite}`tsimpoukelli2021multimodal`. A imporla è stato LLaVA, che ha
dimostrato che una proiezione bastava.

```{figure} ../figures/vlm-connettori.svg
:name: fig-vlm-connettori
:alt: Tre architetture affiancate con lo stesso encoder visivo congelato in basso e lo stesso modello di linguaggio in alto, disegnato congelato come nella prima fase di addestramento; cambia solo il pezzo in mezzo. A sinistra Flamingo, con un Perceiver Resampler che produce 64 token e li inietta in nuovi strati di cross-attention gated inseriti fra i blocchi congelati del modello di linguaggio. Al centro BLIP-2, con un Q-Former in cui 32 query apprese interrogano l'immagine e ne escono 32 token messi in testa al prompt. A destra LLaVA nella versione 1.5, con un proiettore che porta ogni patch nello spazio dei token e consegna 576 token in testa al prompt. Il pezzo che si addestra è in terracotta piena, quelli congelati hanno il contorno tratteggiato.
:width: 85%

Gli stessi due modelli, collegati da tre connettori diversi (a destra quello di
LLaVA-1.5). Il numero di parametri del connettore scende da sinistra a destra
(miliardi, poi 188 milioni, poi 21). I primi due connettori comprimono
l'immagine a un numero fisso di vettori (64 e 32, qualunque immagine arrivi); il
terzo, che è il più leggero dei tre, non comprime affatto e consegna un token
per ogni patch. Il modello di linguaggio è disegnato come nella prima fase di
addestramento: in LLaVA, nella seconda, si riaddestra anche lui.
```

Come mostra la {numref}`fig-vlm-connettori`, i blocchi alle estremità restano
sempre gli stessi. Cambia il connettore, e con lui cambiano due
caratteristiche: il numero di parametri che si addestrano, che da sinistra a
destra cala di quasi tre ordini di grandezza, e la presenza o l'assenza di una
compressione. Le prime due colonne comprimono e la terza no, e [a decidere
quale delle tre soluzioni si sia diffusa è stata questa distinzione, più del
numero dei parametri]{.pt-matita}.

### Aggiungere strati nuovi dentro il modello congelato

La prima risposta, quella di Flamingo {cite}`alayrac2022flamingo` nel 2022, non
mette il connettore *prima* del modello di linguaggio, ma al suo interno. Fra i
blocchi congelati si inseriscono strati nuovi di cross-attention, in cui le
query vengono dal testo e le chiavi e i valori dall'immagine (il testo chiede,
l'immagine risponde). Questi strati, insieme al modulo che prepara i vettori
visivi, sono l'unica parte che si addestra, mentre l'encoder visivo e il modello
di linguaggio restano entrambi fermi. Nella versione di Flamingo da nove
miliardi di parametri si inserisce uno strato nuovo ogni quattro blocchi, in
quella da ottanta uno ogni sette.

Inserire in un modello già addestrato degli strati inizializzati a caso è però
pericoloso. Al primo passo questi strati producono soltanto rumore, che si somma
alle attivazioni costruite in mesi di addestramento, e il comportamento che si
voleva conservare si degrada prima ancora che gli strati nuovi abbiano imparato
qualcosa. Flamingo evita il problema con uno scalare per ogni sotto-strato.

`````{tab} Elementare

A un impianto audio già regolato bene si deve aggiungere un secondo microfono.
Se lo si accende a un volume qualsiasi, rovina il concerto. Allora lo si collega
con il volume a zero: l'impianto suona come prima, come se il microfono non ci
fosse. Poi il volume si alza, se e quanto serve, ma ha un limite: al massimo il
microfono nuovo entra a volume pieno, e oltre non lo si può amplificare.

Ogni strato nuovo è fatto di due parti, una che va a guardare l'immagine e una
che rielabora il materiale raccolto, e ciascuna è collegata come il microfono,
con il suo volume: un unico numero che moltiplica la sua uscita prima che questa
si sommi al resto, e quel numero parte da zero. [Al
primo istante l'immagine non influenza nulla, e il modello si comporta
esattamente come prima]{.pt-matita}. Poi l'addestramento scopre che alzare il
volume conviene, perché aiuta a indovinare le parole giuste, e lo alza
gradualmente.

Resta il problema di quante liste di numeri consegnare. Un'immagine ne produce
centinaia, un video centinaia per ogni fotogramma, e gli strati nuovi dovrebbero
confrontarsi con tutte, a ogni piano del modello, con un costo che cresce con la
durata del video. Se ne occupa il **Perceiver Resampler**, un modulo che produce
sempre 64 liste, qualunque sia il materiale in ingresso: da quel punto in poi il
costo non dipende più dal formato.

Le 64 liste in uscita corrispondono a 64 domande fisse, che il Resampler ha
imparato a porre durante l'addestramento. Per ciascuna domanda esamina tutto il
materiale in ingresso, prende soprattutto dalle parti che rispondono meglio e
scrive la risposta nella lista corrispondente. La lista numero uno è quindi
sempre la risposta alla domanda numero uno, per una foto come per un'ora di
video. Il Resampler funziona come un modulo prestampato con 64 righe, una per
domanda, e non come un imbuto tarato su una certa quantità: che il materiale sia
poco o tanto, cambia soltanto il punto da cui ciascuna riga prende le
informazioni.

Gli strati nuovi e il Resampler, insieme, contano miliardi di parametri, cioè di
numeri da imparare: formano un modello dentro il modello.

`````

`````{tab} Superiore

Il meccanismo si chiama **tanh gating**. Ogni sotto-strato aggiunto non si somma
al flusso residuale come $\mathbf{x} \leftarrow \mathbf{x} +
\mathrm{XAttn}(\mathbf{x}, \mathbf{R})$, ma come

$$
\mathbf{x} \;\leftarrow\; \mathbf{x} + \tanh(\alpha)\, \mathrm{XAttn}\big(\mathbf{x},\, \mathbf{R}\big),
$$

dove $\mathbf{x}$ sono le attivazioni del testo che attraversano il modello
congelato, $\mathbf{R}$ sono i vettori visivi già preparati dal modulo a monte,
$\mathrm{XAttn}$ è la cross-attention (query da $\mathbf{x}$, chiavi e valori da
$\mathbf{R}$) e $\alpha$ è uno scalare appreso, inizializzato a zero. Ogni
blocco aggiunto ne ha due, uno per la cross-attention e uno per il feed-forward
che la segue: lo stesso schema avvolge anche questo secondo sotto-strato, e da
qui viene il nome *gated cross-attention dense*. Poiché $\tanh(0) = 0$, [alla
prima iterazione ogni blocco aggiunto è esattamente l'identità, e la funzione
calcolata dalla rete coincide, token per token, con quella del modello di
partenza]{.pt-matita}. L'inizializzazione è quindi esatta, e non soltanto
«piccola»: si parte da un punto di cui si conoscono le prestazioni. Si noti
inoltre che $\tanh$ produce un gate limitato in $(-1, 1)$, che non fa esplodere
il ramo nuovo quando $\alpha$ cresce.

A monte, il **Perceiver Resampler** risolve il problema del formato variabile. È
un modulo di attenzione in cui fanno da query $K$ latenti appresi $\mathbf{L}
\in \mathbb{R}^{K \times d_r}$, dove $d_r$ è la larghezza del Resampler (nel
lavoro, $K = 64$). Le chiavi e i valori vengono dalla concatenazione
$[\mathbf{Z}; \mathbf{L}]$: le feature visive, appiattite in un'unica sequenza e
già proiettate in $\mathbb{R}^{N \times d_r}$, vengono messe in fila con i
latenti stessi, che quindi calcolano l'attenzione anche su di sé. La
concatenazione avviene lungo l'asse della sequenza, e richiede che la dimensione
delle feature sia la stessa dei latenti. In formula,
$\mathbf{R} = \mathrm{XAttn}(\mathbf{L}, [\mathbf{Z}; \mathbf{L}]) \in
\mathbb{R}^{K \times d_r}$, e l'operazione si ripete per qualche strato, con un
feed-forward dopo ciascuno.

Qualunque sia $N$, che si tratti di una sola immagine o delle feature
spazio-temporali di un video, l'uscita ha sempre $K$ righe, e il costo a valle
diventa indipendente dalla risoluzione e dalla durata. È questa, nel lavoro
originale, la ragione per cui si introduce il Resampler. Le cross-attention,
infatti, accetterebbero un numero qualunque di chiavi e valori, ma con un costo
che cresce con $N$ in ogni strato in cui compaiono. La dipendenza da $N$ resta
soltanto nel Resampler, che si calcola una volta, a monte del modello di
linguaggio: la sua attenzione costa $O\big(K(N+K)d_r\big)$ per strato, una
quantità lineare in $N$.

Il costo in parametri, però, è elevato. Gli strati aggiunti sono blocchi di
attenzione a dimensione piena, distribuiti lungo tutta la pila, e nella variante
più grande la differenza fra il totale dichiarato (ottanta miliardi di
parametri) e il modello di linguaggio congelato su cui si basa (settanta) è
dell'ordine dei dieci miliardi. Il connettore, in questo caso, è a sua volta un
modello di grandi dimensioni, inserito dentro il modello di linguaggio.

`````

### Il Q-Former di BLIP-2

La seconda risposta, il **Q-Former** di BLIP-2 {cite}`li2023blip2` nel 2023,
conserva l'idea della compressione e abbandona quella degli strati inseriti nel
modello di linguaggio. Il connettore torna a essere un modulo esterno, posto fra
i due modelli congelati, e il suo compito è ridurre la griglia delle feature
visive a pochi vettori, che il modello di linguaggio riceve come un normale
prefisso di token.

`````{tab} Elementare

L'idea è la stessa del modulo prestampato, con due differenze: le righe sono 32,
e il riassunto non entra nel modello di linguaggio ma gli viene messo davanti,
come se fosse l'inizio della domanda.

Davanti a qualunque fotografia, un assistente compila sempre lo stesso
questionario di 32 domande. Nessuno gli detta le domande: le ha scritte lui
durante l'addestramento, scegliendo quelle le cui risposte servivano di più a
chi poi doveva parlare dell'immagine, e confrontandole fra loro perché non
chiedessero due volte la stessa cosa. Potrebbero essere domande come «che
oggetti ci sono» o «dove stanno l'uno rispetto all'altro», ma anche domande che
non sapremmo formulare a parole, e che a noi non verrebbero in mente.

L'assistente ha messo a punto le domande in due tempi. Nel primo ha lavorato con
le foto e le loro didascalie, correggendo le domande finché dalle risposte si
riusciva a riconoscere la didascalia giusta, o a scriverla: è il gioco degli
appaiamenti della sezione sull'allineamento, con in più la scrittura della
didascalia. Solo nel secondo tempo le risposte sono state consegnate al modello
di linguaggio, che doveva scrivere a partire da esse. Senza il primo tempo,
l'assistente imparerebbe a scegliere le domande soltanto dall'uso che il modello
di linguaggio riesce a fare delle risposte, e nelle prove degli autori il
risultato peggiora molto: con uno dei due modelli di linguaggio provati, anzi,
peggiora via via che l'addestramento procede.

A ogni foto nuova, l'assistente pone le 32 domande, la guarda per rispondere e
consegna 32 risposte. Da quel momento [il modello di linguaggio
dispone soltanto di quelle risposte, e non vede più la foto]{.pt-matita}.

In questo sistema l'encoder produce 257 liste per ogni foto: l'immagine ha 224
puntini di lato e le tessere 14, quindi le tessere sono 16 per riga e 16 per
colonna, 256 in tutto, a cui si aggiunge una lista che riassume l'intera
fotografia. Con un'immagine da 336 puntini le tessere sono invece 576, senza
contare la lista di riassunto: il loro numero dipende dalla dimensione della
foto e da quella della tessera, e non è mai fisso.

Da 257 liste si scende quindi a 32, otto volte meno. Ciascuna risposta, poi, è
anche più corta: contiene 768 numeri, invece dei 1024 con cui l'encoder descrive
una tessera. In tutto passano $32 \times 768$ numeri invece di $257 \times
1024$, circa undici volte meno.

A compilare il questionario è un modulo dedicato, con 188 milioni di parametri:
poca cosa accanto ai due modelli che collega.

`````

`````{tab} Superiore

Il Q-Former è un piccolo Transformer, inizializzato con i pesi di BERT-base e
con 188 milioni di parametri in totale, che riceve un insieme di query apprese
$\mathbf{Q} \in \mathbb{R}^{M \times d_q}$, con $M = 32$ e $d_q = 768$. Le query
non dipendono dall'immagine: sono parametri del modello, come una matrice di
pesi. All'interno dei blocchi si alternano due interazioni. La prima è una
self-attention fra le query, che permette loro di specializzarsi e di non
estrarre tutte la stessa informazione; la seconda è una cross-attention verso le
feature congelate dell'immagine, inserita ogni due blocchi, in cui l'immagine
fornisce chiavi e valori.

$$
\mathbf{Z}_{\text{out}} = \mathrm{QFormer}_\theta\big(\mathbf{Q},\, \mathbf{Z}\big) \in \mathbb{R}^{32 \times 768},
\qquad
\mathbf{E} = \mathbf{Z}_{\text{out}} \mathbf{W}_{\text{proj}},
$$

dove $\mathbf{Z}$ sono le feature dell'encoder visivo, $\theta$ i parametri del
Q-Former e $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{768 \times d_t}$ una
proiezione lineare che porta le uscite alla dimensione degli embedding del
modello di linguaggio. Il collo di bottiglia è dimensionato di proposito: con un
ViT-L/14 le feature visive sono $257 \times 1024$ e l'uscita è $32 \times 768$,
cioè un numero di valori inferiore di un fattore $10{,}7$. [Le query non possono
quindi conservare tutta l'informazione, e sono costrette a
selezionarla]{.pt-matita}.

L'addestramento avviene in due fasi, e la prima serve a stabilire che cosa
selezionare. In questa fase il Q-Former è collegato soltanto all'encoder visivo
e ottimizza congiuntamente tre obiettivi: uno contrastivo fra immagine e testo,
la generazione di testo condizionata all'immagine e la classificazione binaria
dell'appaiamento fra immagine e testo.

Il Q-Former ha qui anche una parte testuale, che condivide con le query gli
strati di self-attention, e i tre obiettivi differiscono soltanto per la
maschera di attenzione. Nell'obiettivo contrastivo query e testo non si vedono,
e la somiglianza è il massimo calcolato sulle 32 query. Nella generazione il
testo vede le query e, in modo causale, sé stesso, mentre le query non vedono il
testo. Nella classificazione dell'appaiamento query e testo si vedono a vicenda.
Le query sono così costrette a raccogliere dall'immagine ciò che serve a
scrivere il testo, perché il testo può accedere all'immagine soltanto
attraverso di loro.

Solo nella seconda fase l'uscita viene proiettata e passata al modello di
linguaggio congelato, con la sola loss di modellazione del linguaggio. Senza la
prima fase il Q-Former riceve il segnale di addestramento soltanto attraverso il
modello di linguaggio congelato, come il Perceiver Resampler di Flamingo. In
questo caso, nelle prove degli autori, le prestazioni zero-shot nel rispondere
a domande sulle immagini calano molto, e con OPT come modello di linguaggio
peggiorano anzi via via che l'addestramento procede, per dimenticanza
catastrofica.

`````

### Una matrice, e basta

La terza risposta, LLaVA {cite}`liu2023visual`, dello stesso 2023, [è la più
semplice: non comprime, non usa query apprese e non aggiunge strati
nuovi]{.pt-matita}. Il connettore è una matrice, detta **proiettore**
(*projector*): il vettore di ogni patch viene moltiplicato per questa matrice e
diventa un token, e i token vengono messi davanti al prompt come se fossero
parole.

`````{tab} Elementare

Una matrice è una tabella di conversione, e funziona come una ricetta a dosi
fisse: ogni numero in uscita è una miscela dei numeri in ingresso, sempre con le
stesse dosi, stabilite una volta per tutte durante l'addestramento. Nel caso di
LLaVA la lista in ingresso è la descrizione di una tessera prodotta dall'encoder
(1024 numeri), e quella in uscita è un token nel formato che il modello di
linguaggio si aspetta (4096 numeri). Una tessera entra e un token esce: non c'è
selezione, né riassunto, né una domanda decisa in anticipo.

Quanto è grande una tabella del genere? Ha una casella per ogni coppia «numero
in ingresso, numero in uscita», cioè $1024 \times 4096$ caselle, poco più di
quattro milioni, e ogni casella è un parametro, un numero che l'addestramento
regola. Il modello di linguaggio a cui la tabella è collegata ha sette miliardi
di parametri, e la tabella ne aggiunge appena lo $0{,}06\%$, sei centesimi di
punto percentuale.

Una versione successiva, LLaVA-1.5 {cite}`liu2024improved`, mette due tabelle in
sequenza invece di una e usa immagini da $336$ puntini invece che da $224$: è la
versione da 576 tessere. La prima tabella ha le stesse dimensioni di quella del
primo LLaVA, $1024 \times 4096$; la seconda riceve un token già tradotto, e
quindi è da $4096 \times 4096$, quattro volte più grande. In tutto fanno ventuno
milioni di parametri, lo $0{,}3\%$ del modello di linguaggio: una quantità
ancora trascurabile, ma cinque volte quella della versione originale.

`````

`````{tab} Superiore

$$
\mathbf{H}_v = \mathbf{Z}_v \mathbf{W},
\qquad
\mathbf{W} \in \mathbb{R}^{d_v \times d_t},
$$

dove $\mathbf{Z}_v \in \mathbb{R}^{N \times d_v}$ sono le feature dell'encoder
visivo congelato, $\mathbf{W}$ è l'unico parametro addestrato nella prima fase e
$\mathbf{H}_v \in \mathbb{R}^{N \times d_t}$ sono i token visivi, che
appartengono allo stesso spazio degli embedding delle parole. La mappa è lineare
e si applica patch per patch: le righe non interagiscono fra loro, e $N$ non si
riduce.

Ad esempio, con $d_v = 1024$ (un ViT-L/14) e $d_t = 4096$ (un modello di
linguaggio da sette miliardi di parametri), $\mathbf{W}$ ha $1024 \times 4096
\approx 4{,}2$ milioni di parametri, cioè lo 0,06% del modello di linguaggio.
Una versione successiva, LLaVA-1.5 {cite}`liu2024improved`, sostituisce la mappa
lineare con un percettrone a due strati (`Linear` $\to$ GELU $\to$ `Linear`),
che porta il connettore a circa 21 milioni di parametri, lo $0{,}3\%$ del
totale. La stessa versione alza anche la risoluzione da $224$ a $336$ pixel, e
quindi il numero di token visivi da 256 a 576.

`````

Rispetto ai miliardi di parametri della prima risposta e ai 188 milioni della
seconda, il proiettore è di un altro ordine di grandezza. È la strada presa
dalla famiglia di LLaVA e da molti dei modelli aperti venuti dopo.

## Perché si è diffuso il più semplice

Il Q-Former è più sofisticato, e la cross-attention con il gate di Flamingo
protegge meglio il comportamento del modello congelato; eppure, nei modelli
aperti della famiglia di LLaVA, si è imposta la matrice. La ragione di principio
è che [gli altri due connettori comprimono, cioè scelgono quali informazioni
dell'immagine contano prima di conoscere la domanda]{.pt-matita}, e quello che
sembrava un pregio si rivela un difetto. Questa ragione, però, vale entro certi
limiti: in sistemi più grandi la cross-attention è ancora in uso.

`````{tab} Elementare

Un collega ti prepara i documenti per una riunione. Se lavora in modo
efficiente, legge per te un fascicolo di quaranta pagine e ti consegna dieci
righe di riassunto: un lavoro veloce, comodo e quasi sempre sufficiente. Se
lavora in modo meno efficiente, ti mette sulla scrivania il fascicolo intero e
ti lascia sfogliarlo.

Finché in riunione arrivano le domande che il collega aveva previsto, il
riassunto è di gran lunga la scelta migliore. Ma il giorno in cui qualcuno
chiede il numero scritto in una nota a piè di pagina, a pagina dodici, il
riassunto non lo contiene, e non c'è nemmeno modo di andarlo a cercare, perché
il collega si è portato via il fascicolo.

I connettori che comprimono sono il collega efficiente: nella versione di base
scrivono il riassunto sempre allo stesso modo, prima di sentire la domanda. Il
proiettore è il fascicolo lasciato sulla scrivania: occupa contesto (576 tessere
prendono posto e tempo di calcolo), ma non butta via niente, e a scegliere che
cosa serve è l'attenzione del modello di linguaggio, quando la domanda è già
arrivata.

Il fascicolo sulla scrivania, però, funziona finché le pagine sono quaranta. Se
fossero quattromila (una fotografia enorme, oppure un'ora di video, un
fotogramma dopo l'altro), sfogliarle tutte a ogni domanda sarebbe impossibile, e
il collega che riassume tornerebbe ad avere ragione. Il numero delle pagine
consegnate, poi, conta più del modo in cui le si sceglie: a parità di numero,
scegliere in un modo o nell'altro cambia meno di quanto si penserebbe.

Ne deriva una regola generale, che vale entro questi confini: quando il collo di
bottiglia è l'informazione, e non il calcolo, conviene rimandare la selezione al
momento in cui si conosce la domanda.

`````

`````{tab} Superiore

La questione riguarda il **condizionamento**, cioè ciò che si sa del compito nel
momento in cui si sceglie che cosa conservare. Un connettore con $M \ll N$ è un
canale a capacità fissa, e la funzione $g_\theta$ che decide che cosa lasciar
passare viene appresa marginalizzando sulla distribuzione dei compiti visti in
addestramento. Il riassunto che produce è quindi quello ottimo *in media*.

All'inferenza, però, il compito coincide con la domanda che l'utente ha scritto,
e cessa di essere una variabile aleatoria. Il connettore, tuttavia, non vede la
domanda: i token visivi si calcolano prima di leggere il prompt, e nel Q-Former
questo vale per costruzione, dato che le query sono parametri. L'informazione
scartata è irrecuperabile, e viene scartata prima che sia disponibile il
condizionamento in base al quale conterebbe.

Con $M = N$ e una mappa iniettiva, invece, a monte non si scarta alcuna
informazione. La selezione è delegata all'attenzione del modello di linguaggio,
che opera con query derivate dal testo, quindi condizionate alla domanda, e
agisce a ogni strato e in ogni testa, non una volta sola. Così la compressione
non scompare, ma cambia posto: da preprocessing fisso diventa attenzione
dinamica.

In generale, quando il collo di bottiglia è informativo e non computazionale, la
selezione va rimandata al punto del sistema in cui è disponibile il massimo
condizionamento. È la stessa logica per cui il collo di bottiglia del seq2seq
classico è stato superato con l'attenzione di Bahdanau, e non con un vettore di
contesto più grande.

Il principio ha però dei limiti. La cecità alla domanda, anzitutto, non è
inevitabile: InstructBLIP {cite}`dai2023instructblip` la elimina passando
l'istruzione al Q-Former insieme alle query. Inoltre, a parità di numero di
token, uno studio di ablazione sistematico {cite}`mckinzie2024mm1` trova che il
tipo di connettore conta poco, mentre contano l'encoder, la risoluzione e il
numero di token visivi che arrivano al modello. La ragione di principio vale
quindi contro la compressione più che a favore della matrice.

Nemmeno la cross-attention è scomparsa. Llama 3 la inserisce dopo ogni quarto
strato del modello di linguaggio {cite}`grattafiori2024llama3`, e nella versione
da 405 miliardi di parametri gli strati aggiunti ne contano circa cento
miliardi. NVLM, confrontando le due architetture a parità di condizioni, trova
la cross-attention più efficiente sulle immagini ad alta risoluzione, mentre
l'architettura che mette i token visivi nella sequenza del modello di
linguaggio è più accurata sull'OCR {cite}`dai2024nvlm`.

Quanto ai token visivi, su immagini ad alta risoluzione, documenti e video sono
il contesto e la KV cache a riempirsi per primi, e oltre i $6 d_t$ token prevale
il termine quadratico dell'attenzione. In questi casi il collo di bottiglia
ridiventa *computazionale*, e la compressione ha di nuovo senso; la sezione
sulla risoluzione ricava questa soglia. Infine, le query apprese restano utili
nel loro ambito, e ricompaiono nei sistemi in cui i token visivi sarebbero
troppi.

`````

## Due tempi, in quest'ordine

Il connettore si addestra in due fasi, che usano la stessa loss ma dati diversi,
e aggiornano insiemi di parametri diversi. È la procedura del primo LLaVA, in
cui saltare la prima fase faceva perdere qualche punto di accuratezza nelle
prove degli autori.

**Prima fase, allineamento delle feature.** Si congela tutto e si addestra
soltanto il connettore, su coppie immagine-didascalia e con l'obiettivo consueto
di un modello di linguaggio: data l'immagine, generarne la didascalia, una
parola dopo l'altra. Nel primo lavoro su LLaVA questa fase usa 595 000 coppie,
filtrate da un grande corpus di immagini e testi raccolti dal web. [Ai due
modelli non si insegna niente di nuovo: si insegna al connettore dove
scrivere]{.pt-matita}, cioè si allineano le feature visive alla regione dello
spazio che il modello di linguaggio sa già leggere, nello stesso senso
geometrico visto nella sezione sull'allineamento.

**Seconda fase, *visual instruction tuning*.** Si scongela anche il modello di
linguaggio, mentre l'encoder visivo di norma resta fermo, e l'addestramento
continua su dialoghi che riguardano immagini. È l'instruction tuning descritto
nella {doc}`sezione sul post-training </Transformers/post-training>`, applicato
a un modello che ora è in grado di vedere. Anche qui serve poco materiale
rispetto al pre-addestramento del modello di linguaggio: 158 000 esempi nel
primo LLaVA, 665 000 in LLaVA-1.5 {cite}`liu2024improved`.

`````{tab} Elementare

Perché due fasi e non una sola? Perché si tratta di due lezioni diverse, e la
prima protegge la seconda da un rischio.

La prima lezione è di sola traduzione: il connettore deve imparare a consegnare
le sue liste nel formato che il modello di linguaggio sa già leggere. Se in
questa fase lasciassi libero anche il modello di linguaggio, questo potrebbe
adattarsi alle liste approssimative che il connettore gli manda all'inizio, e
il connettore non avrebbe più motivo di mandarle corrette. Sarebbe come
un'orchestra che si adegua agli errori di un principiante, invece di aspettare
che impari.

La seconda lezione riguarda il comportamento: il modello deve rispondere alla
domanda, e non limitarsi a descrivere la foto. In questa fase il modello di
linguaggio deve poter cambiare, perché il compito non è più quello su cui era
stato addestrato.

Il rischio dell'orchestra esiste, ma si può evitare. Uno studio successivo ha
provato a svolgere le due lezioni insieme, con un procedimento accurato, e ha
ottenuto lo stesso risultato risparmiando dal 20 al 25% del calcolo. L'ordine
in due fasi resta quindi una cautela, da verificare caso per caso.

`````

`````{tab} Superiore

Le due fasi ottimizzano la stessa forma di loss, la cross-entropia
autoregressiva sui token della risposta,

$$
\mathcal{L}(\theta) = - \sum_{t} \log p_\theta\big(y_t \mid y_{<t},\, \mathbf{H}_v,\, \mathbf{x}\big),
$$

dove $y_t$ è il token al passo $t$, $\mathbf{H}_v$ sono i token visivi e
$\mathbf{x}$ è il prompt testuale. Le fasi differiscono soltanto per i parametri
che stanno in $\theta$ e per la natura dei dati.

Nella prima fase $\theta$ contiene i soli parametri del connettore e i dati sono
coppie immagine-didascalia. Il compito è quasi geometrico: portare le feature
visive nella regione dello spazio di embedding che il modello di linguaggio sa
già leggere. Nella seconda fase $\theta$ include anche i pesi del modello di
linguaggio e i dati sono conversazioni multi-turno. La loss è mascherata sui
token dell'istruzione e su quelli visivi: il modello li legge, ma non viene
penalizzato per non saperli generare.

Fondere le due fasi espone il modello di linguaggio a un connettore non ancora
allineato, ed è il rischio classico dell'ottimizzazione congiunta di due
componenti mal condizionati. Uno studio sistematico successivo
{cite}`karamcheti2024prismatic` trova però che, con una procedura di
addestramento accurata, una sola fase dà risultati uguali o migliori e risparmia
fra il 20 e il 25% del calcolo.

`````

La seconda fase presenta una particolarità di metodo, e un limite evidente. I
dati di istruzione visiva del primo LLaVA non sono stati scritti da persone che
guardavano le fotografie, ma generati da un modello di solo testo. Di ogni
immagine quel modello riceveva soltanto due sostituti in forma di testo: le
didascalie già disponibili e le coordinate dei riquadri degli oggetti annotati.
A partire da questo materiale generava conversazioni, descrizioni dettagliate e
domande di ragionamento, per un totale di 158 000 esempi (58 000 dialoghi,
23 000 descrizioni, 77 000 ragionamenti).

È un caso di dati sintetici che ha funzionato, e per una ragione precisa: lo
scopo non era dare al modello conoscenze nuove (quelle che servivano stavano già
nelle annotazioni), ma insegnargli un formato, cioè che a una domanda si
risponde.

Il limite è che il generatore dei dati non ha mai visto le immagini. Ciò che
manca nelle didascalie e nei riquadri manca anche nei dati, mentre ciò che il
generatore inventa dentro un ragionamento plausibile vi finisce come se fosse
vero. Chi si addestra su quel materiale ne eredita lo stile, e con lo stile la
sicurezza con cui il generatore afferma cose che non poteva sapere.

Nelle prove di HalluciDoctor, ad esempio, MiniGPT-4 e mPLUG-Owl, rifiniti su
quei 158 000 esempi, nominano almeno un oggetto inesistente rispettivamente nel
35,0% e nel 32,6% delle descrizioni dettagliate. Se prima si ripuliscono i dati
dalle affermazioni che le immagini non confermano, le quote scendono al 19,6% e
al 22,2% {cite}`yu2024hallucidoctor`. La {doc}`sezione sull'allucinazione visiva
</VisioneLinguaggio/vedere-quel-che-non-ce>` tornerà sull'argomento; per ora
basta osservare che una parte del difetto nasce durante l'addestramento, e non
nel momento in cui il modello risponde.

## Il connettore in dieci righe

In PyTorch il proiettore si scrive in poche righe: due strati lineari con una
non linearità fra l'uno e l'altro.

```python
import torch
from torch import nn


class Proiettore(nn.Module):
    """Porta le feature dell'encoder visivo nello spazio dei token del testo."""

    def __init__(self, d_visione: int, d_testo: int):
        super().__init__()
        self.rete = nn.Sequential(
            nn.Linear(d_visione, d_testo),
            nn.GELU(),
            nn.Linear(d_testo, d_testo),
        )

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        # patch: (B, N, d_visione) -> (B, N, d_testo). Una patch, un token.
        return self.rete(patch)


proiettore = Proiettore(d_visione=1024, d_testo=4096)
print(sum(p.numel() for p in proiettore.parameters()))
```

```text
20979712
```

Più importante del proiettore è il modo in cui i token visivi arrivano al
decoder: [entrano dallo stesso ingresso delle parole]{.pt-matita}.

```{code-block} python
:class: pt-non-eseguibile

# primo tempo: encoder e llm sono pre-addestrati e congelati, si addestra solo
# il proiettore (nel secondo tempo si toglie llm da questo ciclo)
for modulo in (encoder, llm):
    for p in modulo.parameters():
        p.requires_grad = False

with torch.no_grad():
    patch = encoder(immagine)          # (B, 576, 1024): la griglia di feature

token_visivi = proiettore(patch)       # (B, 576, 4096): ora sono "parole"

# llm è un modello causale della libreria transformers: espone la tabella
# degli embedding e accetta gli embedding già calcolati al posto degli id
tabella = llm.get_input_embeddings()
prefisso = tabella(id_prima)           # (B, T1, 4096) il testo che precede
suffisso = tabella(id_dopo)            # (B, T2, 4096) la domanda vera e propria

# la sequenza che entra nel decoder: testo, immagine, testo. Tutto insieme.
ingresso = torch.cat([prefisso, token_visivi, suffisso], dim=1)

uscita = llm(inputs_embeds=ingresso, attention_mask=maschera, labels=etichette)
```

Si noti, anzitutto, che l'architettura del modello di linguaggio resta intatta:
gli si passa `inputs_embeds` al posto degli identificativi dei token, e da quel
punto in poi il modello non sa che 576 delle sue posizioni vengono da una
fotografia. Ne segue che i 576 token ricevono le posizioni unidimensionali della
sequenza, in ordine raster (riga dopo riga), e che la griglia $24 \times 24$
arriva al modello solo perché le feature dell'encoder contengono già la
posizione di ogni patch. Per questo Qwen2-VL {cite}`wang2024qwen2vl` estende la
RoPE a tre componenti: tempo, altezza e larghezza.

Quanto a `etichette`, nelle posizioni visive e in quelle dell'istruzione va
messo il valore che segnala «ignora» (in PyTorch, `-100`), perché il modello
deve leggere quei token senza essere penalizzato per non saperli generare.

## Dove porta questa strada, e dove si ferma

Il connettore supera in parte il limite con cui si era chiusa la sezione
sull'allineamento. Un modello che *legge* l'immagine token per token, invece di
comprimerla in un vettore solo, ha almeno i mezzi per descrivere le relazioni
fra gli oggetti, e non soltanto per elencarli. Ed è un risultato che si ottiene
partendo da due modelli già addestrati (la seconda fase riaddestra il modello
di linguaggio, ma con poco materiale). Che il modello usi davvero questi mezzi è
un'altra questione, e la {doc}`sezione sull'allucinazione visiva
</VisioneLinguaggio/vedere-quel-che-non-ce>` mostra quanto spesso non lo faccia.

Restano aperte due domande. La prima riguarda la scrittura: se l'immagine entra
dallo stesso ingresso delle parole, perché non farne delle parole vere, simboli
di un vocabolario, così che il modello possa anche *scriverne*? Se ne occupa la
{doc}`sezione sulla fusione </VisioneLinguaggio/fusione-precoce-tardiva>`. La
seconda domanda riguarda il dettaglio. Per riconoscere una scena bastano 576
token, ma per leggere una tabella stampata dentro la fotografia non bastano.
Aumentare il numero dei token, d'altra parte, occupa contesto e KV cache in
proporzione, e oltre qualche decina di migliaia di token pesa anche il termine
quadratico. Il costo del dettaglio, trattato nella {doc}`sezione che porta quel
nome </VisioneLinguaggio/risoluzione-e-dettaglio>`, è il vero limite pratico
dei sistemi descritti finora.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il connettore nasce da un problema di risorse. I modelli che sanno guardare
  una foto e quelli che sanno scrivere esistono già, e dietro ciascuno ci sono
  mesi di calcolo: si cerca quindi il componente più piccolo da addestrare
  perché i due comincino a parlarsi. Tenere fermi i due modelli è anche una
  garanzia: riaddestrarli farebbe loro dimenticare parte delle proprie
  competenze.
- Al connettore si chiedono due compiti insieme: tradurre la descrizione di una
  tessera d'immagine nel formato che il modello di linguaggio si aspetta, e
  decidere quante tessere consegnargli. Il secondo compito conta quanto il
  primo: ogni tessera occupa posto come una parola e resta in memoria per tutta
  la risposta; i confronti, invece, con qualche centinaio di token sono ancora
  una piccola frazione del lavoro.
- Strati nuovi dentro il modello congelato {cite}`alayrac2022flamingo`. Nel
  modello si inseriscono strati in cui il testo chiede e l'immagine risponde,
  collegati con un volume che parte da zero: al primo istante, quindi, il
  modello suona esattamente come prima. Davanti a questi strati il Perceiver
  Resampler riduce a 64 liste di numeri qualunque cosa entri, una foto o un
  video intero, così che il costo degli strati nuovi non cresca con la durata
  del video.
- Questionario fisso {cite}`li2023blip2`. A ogni foto si pongono 32 domande,
  scritte una volta per tutte durante l'addestramento, e se ne ricavano 32
  risposte. Dalle 257 liste con cui l'encoder descrive la foto si scende così a
  32, e siccome ogni risposta è anche un po’ più corta, nel punto più stretto
  passano circa undici volte meno numeri.
- Tabella di conversione {cite}`liu2023visual`. Per ogni tessera che entra esce
  un token, senza alcun riassunto; la tabella ha circa quattro milioni di
  parametri, che diventano una ventina di milioni con le due tabelle in fila di
  LLaVA-1.5.
- Fra i modelli aperti ha prevalso il connettore più semplice, e la ragione più
  solida è un argomento contro il riassunto: riassumere obbliga a scegliere
  prima di sapere qual è la domanda. È meglio lasciare sulla scrivania il
  fascicolo intero, finché lo si può sfogliare: occupa posto, ma a scegliere è
  il modello di linguaggio, quando la domanda è già arrivata. La regola ha dei
  limiti: a parità di pagine consegnate, il modo in cui le si sceglie conta
  poco.
- L'addestramento avviene in due fasi: prima si addestra il solo connettore su
  coppie immagine-didascalia, per imparare dove scrivere, poi si passa ai
  dialoghi sulle immagini, con il modello di linguaggio libero di cambiare.
  Svolto tutto insieme, con cura, l'addestramento dà lo stesso risultato. I
  dialoghi del primo LLaVA li ha scritti un modello di solo testo, che non aveva
  mai visto le foto: è materiale inventato che ha funzionato, ma che trasmette
  anche i difetti di chi l'ha scritto.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il connettore nasce da una domanda economica. Encoder visivi e modelli di
  linguaggio esistono già, e addestrarli è costato milioni: si cerca quindi il
  più piccolo modulo addestrabile che li metta in comunicazione. Congelare i
  pesi protegge anche dalla dimenticanza catastrofica.
- Svolge due compiti insieme: cambia spazio (da $d_v$ a $d_t$) e
  decide quanti token visivi entrano nel contesto. Il secondo compito pesa
  quanto il primo. Ogni token occupa contesto e KV cache, che crescono
  linearmente (mezzo MiB per token in un modello da sette miliardi con
  attenzione multi-testa), mentre con qualche centinaio di token il termine
  quadratico dell'attenzione vale pochi punti percentuali del costo.
- Cross-attention gated {cite}`alayrac2022flamingo`. Fra i blocchi congelati si
  inseriscono strati nuovi, con due gate $\tanh(\alpha)$ per blocco e gli
  $\alpha$ inizializzati a zero, così all'inizio il modello è *esattamente*
  quello di prima. Un Perceiver Resampler porta un numero variabile di feature a
  64 token fissi, e rende il costo a valle indipendente da $N$. I miliardi di
  parametri stanno negli strati aggiunti, non nel Resampler.
- Q-Former {cite}`li2023blip2`. Un insieme di 32 query apprese interroga
  l'immagine in cross-attention e ne estrae 32 vettori; il modulo ha 188 milioni
  di parametri e si addestra in due fasi, e senza la prima le prestazioni calano
  molto. Proiettore {cite}`liu2023visual`: una matrice, sostituita in LLaVA-1.5
  {cite}`liu2024improved` da un MLP a due strati, e ogni patch resta un token (4
  milioni di parametri la sola matrice, 21 con l'MLP).
- Nei modelli aperti della famiglia di LLaVA ha prevalso il connettore più
  semplice. La ragione di principio vale contro la compressione (comprimere
  significa scegliere prima di conoscere la domanda); a parità di token, però,
  il tipo di connettore conta poco {cite}`mckinzie2024mm1`, e la cross-attention
  resta in sistemi come Llama 3. Quando il collo di bottiglia è l'informazione e
  non il calcolo, conviene rimandare la selezione al punto in cui il
  condizionamento è massimo, cioè all'attenzione del modello di linguaggio. Il
  costo di questa scelta è il contesto occupato, e su immagini ad alta
  risoluzione, documenti e video il collo di bottiglia torna a essere
  computazionale: in questi casi la compressione ha di nuovo senso.
- L'addestramento avviene in due fasi con la stessa loss: prima il solo
  connettore su coppie immagine-didascalia, poi il *visual instruction tuning*
  con il modello di linguaggio scongelato. Con una procedura accurata una sola
  fase dà lo stesso risultato, con il 20-25% di calcolo in meno
  {cite}`karamcheti2024prismatic`. I dati di istruzione del primo LLaVA furono
  generati da un modello di solo testo a partire da didascalie e riquadri: sono
  dati sintetici che funzionano, ma che trasmettono anche i difetti del
  generatore.
```

`````
