---
titolo_ricerca: "Fusione precoce e tardiva: un vocabolario unico"
descrizione: "Come un modello può parlare solo con parole: quantizzazione
  vettoriale, dove si incontrano i flussi, fusione tardiva e precoce, un
  vocabolario comune."
---
# Un vocabolario solo: fusione tardiva e fusione precoce

Chiedi a un sistema come quelli di {doc}`Innestare gli occhi
</VisioneLinguaggio/innestare-gli-occhi>` di *disegnare* un gatto nero che
salta su un muro, e ti risponderà con delle parole. Potranno essere ottime
parole, capaci di descrivere la scena benissimo, ma non saranno un disegno. La
ragione sta nella testa di uscita del modello, cioè in una softmax su un
vocabolario che contiene soltanto parole: qualunque cosa il modello abbia
capito guardando l'immagine, per comunicarla deve passare da quelle parole.

Fra ciò che il modello legge e ciò che può scrivere c'è dunque
un'asimmetria, ed è una conseguenza dell'architettura: [il sistema ha un
occhio in ingresso e una bocca in uscita, ma nessuna mano]{.pt-matita}. Può
guardare un'immagine e parlarne, ma non può produrla.

`````{tab} Elementare

Quando deve scrivere la parola successiva, il modello ha davanti due cose di
natura diversa. Da una parte ci sono il testo già scritto e la fotografia, che
gli servono per decidere; dall'altra c'è l'elenco da cui deve scegliere, e in
quell'elenco ci sono soltanto parole.

La situazione è quella di un quiz a crocette in cui la fotografia fa parte
della domanda e le risposte possibili sono tutte parole. Per quanto bene il
modello guardi la foto, può soltanto segnare una delle parole, perché fra le
risposte una fotografia non c'è.

`````

`````{tab} Superiore

In formula l'asimmetria è evidente. Un modello costruito innestando un encoder
visivo su un modello di linguaggio {cite}`liu2023visual` calcola

$$
p_\theta(y_t \mid y_{<t},\, E(\mathbf{I})),
\qquad y_t \in V_{\text{testo}},
$$

dove $\mathbf{I}$ è l'immagine, $E$ l'encoder visivo con il suo connettore,
$y_t$ il token prodotto al passo $t$ e $V_{\text{testo}}$ il vocabolario di
uscita. La barra verticale si legge «dato», o «condizionato a», e separa due
ruoli: a sinistra sta l'uscita del modello, a destra la condizione in base
alla quale il modello la produce. L'immagine compare soltanto a destra, cioè
come condizione, e non è uno dei valori che $y_t$ può assumere.

`````

Viene allora spontanea una domanda, che sembra ingenua ed è invece quella
giusta: e se anche l'immagine avesse i suoi token? Se nel vocabolario ci
fossero, accanto alle parole, dei simboli che rappresentano porzioni di
immagine, lo strato di uscita potrebbe scegliere anche quelli, e produrre un
disegno diventerebbe *la stessa operazione* con cui si produce una frase.
L'idea funziona, ma comporta dei costi: il modello va riaddestrato, e con più
difficoltà, mentre il passaggio dai pixel ai simboli perde una parte
dell'informazione.

## Quantizzazione vettoriale: un vocabolario anche per i pixel

La **quantizzazione vettoriale** (*vector quantization*) è la tecnica che si
usa ogni volta che una grandezza continua deve entrare in un modello che lavora
su simboli, cioè sulle voci di un elenco finito. Si fissa un insieme finito di
vettori, detti prototipi, che formano il **codebook**. Ogni vettore
$\mathbf{z}$ prodotto dall'encoder viene sostituito dal prototipo più vicino, e
di $\mathbf{z}$ si conserva soltanto l'indice del prototipo: quell'indice è il
token.

La tecnica viene dalla compressione dei segnali, ed è molto più vecchia del
VQ-VAE {cite}`oord2017neural`, il lavoro che la rende addestrabile: in un
VQ-VAE un encoder e un decoder si addestrano insieme, e fra i due sta la
quantizzazione. Nella sigla, le prime due lettere stanno per *vector
quantized*, le altre per *variational autoencoder*, la famiglia di modelli che
la {doc}`sezione sul latente che si usa
</ModelliLatenti/il-latente-che-si-usa>` esplorerà in dettaglio.

La quantizzazione non serve ai soli pixel: la {doc}`sezione sui codec neurali
</Audio/codec-neurali>` la riprenderà per il suono, con una variante a più
livelli, la quantizzazione vettoriale residua, perché per un'onda sonora un
solo codebook è troppo grossolano. Come per l'immagine, anche per il suono
l'insieme dei simboli va costruito: un'onda è continua, e in natura un
alfabeto dei suoni non esiste.

Applicata ai pixel, l'operazione si riduce a tre passi: l'encoder comprime
l'immagine, ogni vettore che ne esce viene arrotondato al prototipo più
vicino, e del prototipo si tiene soltanto l'indice.

```{figure} ../figures/vq-vae-rappresentazioni-discrete.svg
:name: fig-vq-vae
:alt: "L'immagine entra in un encoder che produce una griglia di vettori continui. Accanto, il codebook appreso elenca un numero finito di vettori-prototipo. Ogni vettore della griglia viene sostituito dal prototipo più vicino, e di ciascuno resta soltanto l'indice: la griglia di vettori diventa così una griglia di numeri interi."
:width: 100%

Da grandezza continua ad alfabeto. L'arrotondamento al prototipo più vicino
perde informazione, ma trasforma un'immagine in una sequenza di numeri interi,
cioè in qualcosa che un modello di linguaggio sa leggere. La freccia
tratteggiata indica il modo in cui l'addestramento aggira l'arrotondamento,
trattandolo come se non ci fosse.
```

Il passaggio decisivo della {numref}`fig-vq-vae` è l'ultimo, quello in cui del
vettore resta soltanto l'indice. Da quel momento [per il modello un'immagine e
una frase sono oggetti dello stesso tipo, cioè sequenze di simboli presi da un
vocabolario finito]{.pt-matita}, e per questo si possono elaborare con lo
stesso Transformer, anche se le loro statistiche restano molto diverse.

`````{tab} Elementare

Un mosaicista ha in magazzino un catalogo di 8.192 campioni diversi, ciascuno
con il suo numero: è tutto ciò di cui dispone, e non copre tutti i colori del
mondo. Per riprodurre una fotografia la divide in tessere di 16 pixel per lato;
poi descrive ogni tessera con una scheda di pochi numeri e sceglie dal catalogo
il campione che le somiglia di più.

Il mosaicista ha costruito da sé il catalogo, guardando migliaia di foto e
tenendo i campioni che servivano più spesso. Alla fine, al posto della
fotografia, ha una lista di numeri di catalogo, uno per tessera, letti riga per
riga come si legge una pagina. Per ricostruire la foto c'è poi un secondo
artigiano, che dal numero di catalogo ridisegna la tessera.

Un catalogo costruito da sé comporta però un rischio: molti campioni non
vengono mai scelti e restano a prendere polvere in magazzino, mentre pochi
altri fanno tutto il lavoro. Il rimedio è rimettere in uso quelli inutilizzati,
oppure fare a meno del catalogo e arrotondare ogni numero della scheda alla
tacca più vicina di un righello fisso.

Su una foto di 512 pixel per lato, ad esempio, le tessere sono 32 per riga e 32
per colonna, in tutto 1.024, e altrettanti sono i numeri della lista: 1.024 sia
per un muro bianco sia per una folla in piazza. È una lista lunga quanto
diverse centinaia di parole in fila.

Ogni numero della lista si scrive con 13 cifre binarie, perché tredici cifre,
ciascuna 0 oppure 1, formano 8.192 combinazioni diverse, una per campione. La
lista intera occupa quindi poco più di 1,6 kilobyte, contro i 786 kilobyte
della foto grezza: circa 470 volte meno.

Il risparmio, però, conta poco (per comprimere esistono già formati appositi).
Ciò che conta è che adesso l'immagine sia una lista di simboli presi da un
elenco fisso, come una frase è una lista di parole prese da un dizionario.

In questo passaggio si sono perse due cose. La prima è la tessera originale: il
campione scelto è il più vicino fra quelli in magazzino, ma non coincide con la
tessera, e la differenza è sparita per sempre. La seconda riguarda l'ordine:
per fare della griglia una lista abbiamo dovuto decidere un ordine di lettura,
riga per riga come per il testo, ma una fotografia non ha un verso di lettura,
e quell'ordine è un'invenzione nostra.

`````

`````{tab} Superiore

Sia $\mathcal{C} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ il codebook appreso
e sia $\mathbf{z}$ il vettore prodotto dall'encoder per una porzione
dell'immagine. La quantizzazione si scrive nella forma che il capitolo
sull'audio riprenderà per il suono,

$$
k^\star = \arg\min_{k \in \{1, \dots, K\}} \lVert \mathbf{z} - \mathbf{e}_k \rVert^2,
$$

dove $k^\star$ è il token della porzione e $\mathbf{z}_q = \mathbf{e}_{k^\star}$
è il prototipo che prende il posto del vettore dell'encoder. Poiché
l’$\arg\min$ non è differenziabile, il gradiente non può attraversare la
quantizzazione. L'ostacolo si aggira con lo **straight-through estimator**
{cite}`bengio2013estimating`, che copia il gradiente del decoder, invariato,
su $\mathbf{z}$, come se l'arrotondamento fosse la funzione identità. In
questo modo, però, ai prototipi non arriva alcun gradiente, e per questo la
perdita del VQ-VAE {cite}`oord2017neural` contiene due termini aggiuntivi,

$$
\mathcal{L} = -\log p(\mathbf{x} \mid \mathbf{z}_q)
+ \lVert \mathrm{sg}[\mathbf{z}] - \mathbf{e}_{k^\star} \rVert^2
+ \beta\,\lVert \mathbf{z} - \mathrm{sg}[\mathbf{e}_{k^\star}] \rVert^2,
$$

dove $\mathrm{sg}$ blocca il gradiente. Il secondo termine avvicina il
prototipo all'uscita dell'encoder; il terzo, con $\beta = 0{,}25$ nel lavoro
originale, impedisce all'encoder di allontanarsi dai prototipi.

Il difetto tipico di questa costruzione è il **collasso del codebook**
(*codebook collapse*): molte voci del codebook non vengono mai scelte. La media
mobile esponenziale, che lo stesso lavoro propone per aggiornare i prototipi al
posto del gradiente, non lo evita, perché sposta soltanto le voci scelte. Lo si
contrasta ricollocando i prototipi inutilizzati, oppure eliminando del tutto il
codebook appreso. In quest'ultimo caso ogni componente del vettore viene
quantizzata separatamente, su una griglia scalare fissa (FSQ
{cite}`mentzer2024finite`, e LFQ {cite}`yu2024language`, in cui ogni componente
diventa $\pm 1$).

Rispetto al suono cambia inoltre la forma del dominio. Il suono si presenta
come una sequenza monodimensionale di frame, l'immagine come un reticolo
bidimensionale di patch, che per diventare una sequenza va linearizzato, di
norma in ordine raster, cioè riga per riga.

**Esempio.** Consideriamo i parametri del tokenizzatore di Chameleon
{cite}`chameleon2024mixed`: $K = 8192$, e un'immagine $512 \times 512$ ridotta
a $1024$ token. Ogni token copre $512^2/1024 = 256$ pixel, cioè una patch di
$16 \times 16$, e vale $\log_2 8192 = 13$ bit.

L'immagine intera occupa $1024 \cdot 13 = 13312$ bit, contro i
$512 \cdot 512 \cdot 3 \cdot 8 = 6\,291\,456$ bit del formato grezzo, con un
fattore di compressione di circa $473$. Il tasso è fisso per costruzione:
qualunque sia il contenuto, l'immagine occupa sempre 1.024 token, né uno in più
per una scena complessa né uno in meno per un muro bianco.

Il vocabolario del modello diventa allora l'unione
$V = V_{\text{testo}} \cup V_{\text{img}}$; in Chameleon è un vocabolario BPE
da 65.536 voci, che comprende le 8.192 dell'immagine. Nella finestra di
contesto, quindi, un'immagine occupa quanto un migliaio di token di testo, cioè
quanto diverse centinaia di parole. Con più immagini il contesto e la KV cache
si riempiono rapidamente; il calcolo completo è nella sezione {doc}`Il costo
del dettaglio </VisioneLinguaggio/risoluzione-e-dettaglio>`.

`````

## Dove si incontrano i due flussi

Ora che anche l'immagine ha i suoi token, si possono definire la fusione
**tardiva** (*late fusion*) e la fusione **precoce** (*early fusion*) nel senso
in cui le intende la letteratura sui modelli a token. È tardiva ogni
architettura che mantiene
un encoder per ciascuna modalità; è precoce quella in cui le modalità entrano
nella stessa sequenza fin dall'ingresso, e un solo Transformer le elabora con
gli stessi pesi.

Con questa definizione, le tre soluzioni descritte nell'apertura del capitolo
si riducono a due categorie. La mappa di CLIP e l'occhio innestato stanno
entrambi dal lato tardivo, e nessuno dei due sa produrre un'immagine. Il
secondo resta tardivo anche quando il connettore fa da prefisso, come in LLaVA,
e i token visivi entrano nel modello di linguaggio fin dal primo strato. [La
differenza fra le due fusioni sta nel modo in cui ciascuna modalità arriva
alla sequenza, e non nella quantità di informazione che immagine e testo si
scambiano]{.pt-matita}: nella fusione tardiva ci arriva con un proprio encoder
già addestrato, in quella precoce con lo stesso vocabolario e gli stessi pesi.

`````{tab} Elementare

Due redazioni di giornale lavorano in modo diverso. Nella prima il fotografo e
il redattore stanno in stanze separate: il fotografo guarda le sue immagini,
riferisce al redattore ciò che ha visto ed esce di scena.

Il fotografo può consegnare un foglietto riassuntivo oppure il fascicolo
intero, e il fascicolo può arrivare sulla scrivania prima che il redattore
scriva la prima riga: in tutti questi casi il lavoro resta diviso allo
stesso modo. Il fotografo lavora con i suoi strumenti, e il redattore che
riceve il materiale ha un solo compito, mettere in fila delle parole.

Da questa redazione, quindi, esce sempre e soltanto un testo, perché chi tiene
la penna non ha mai in mano una macchina fotografica.

Nella seconda redazione lavora una persona sola, il compositore, che ha
davanti a sé una cassa tipografica come quelle dei caratteri mobili: in alcune
caselle ci sono le lettere, nelle caselle accanto i campioni del catalogo del
mosaicista. Lettere
e campioni stanno nella stessa cassa e si prendono allo stesso modo. Il
compositore può mettere in riga tre parole, poi mille campioni, poi altre due
parole, e rileggendo la riga non distingue fra le due cose, perché sono tutti
pezzi di piombo.

Il compositore, quindi, può produrre un'immagine per la stessa ragione per cui
produce una frase: i pezzi dell'una e dell'altra stanno nella stessa cassa.

Questo vantaggio ha però una contropartita. Per mettere in piedi la prima
redazione basta assumere un fotografo che sa già fotografare e un redattore
che sa già scrivere; per la seconda, invece, devi formare il compositore,
spesso da capo, e lui dovrà imparare due competenze insieme, con la stessa
testa.

`````

`````{tab} Superiore

L'apertura del capitolo distingue tre profondità di fusione. Con il criterio
di Chameleon {cite}`chameleon2024mixed`, che guarda soltanto se gli encoder
sono separati per modalità, ne bastano due: i connettori, cioè la via
*intermedia*, ricadono dal lato tardivo.

**Fusione tardiva.** Ciascuna modalità ha il suo encoder, addestrato
separatamente, e le rappresentazioni si combinano dopo che ciascuna è stata
costruita. Nel caso estremo, quello dell'addestramento contrastivo descritto
nella sezione su CLIP, l'unica interazione fra le modalità è un prodotto
scalare fra due vettori. Con i connettori l'interazione è più profonda: le
patch entrano come prefisso, oppure tramite cross-attention a ogni quarto
strato, come in Flamingo-9B. Anche in questo caso, però, l'encoder visivo
resta una rete a sé, i pesi restano in gran parte quelli di due modelli
pre-addestrati separatamente e, soprattutto, la testa di uscita è una softmax
su $V_{\text{testo}}$. Ne segue che la capacità generativa è asimmetrica per
costruzione.

**Fusione precoce.** All'ingresso le due modalità diventano token dello stesso
vocabolario $V$, e da quel punto in poi non esistono più due flussi, ma una
sequenza sola, $\mathbf{s} = (s_1, \dots, s_n)$ con $s_t \in V$. Un unico
Transformer la elabora dal primo all'ultimo strato, con la stessa attenzione e
gli stessi pesi. L'obiettivo è quello della {doc}`sezione sui grandi modelli
linguistici </Transformers/llm>`, a meno di un termine di stabilizzazione,
descritto più avanti insieme all'instabilità che corregge:

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{n} \log p_\theta(s_t \mid s_{<t}),
$$

dove $\theta$ sono i parametri dell'unico modello, e la somma corre su tutti i
token della sequenza, visivi e testuali senza distinzione.

È l'impostazione di Chameleon {cite}`chameleon2024mixed`, che lavora su
sequenze miste. Un'immagine vi compare come un blocco di 1.024 token,
delimitato da due simboli speciali di apertura e di chiusura, e le sequenze di
addestramento alternano i due tipi di token in ordine arbitrario (testo con
immagini in mezzo, immagini con didascalie, pagine web intere).

Si ottiene così la proprietà cercata: siccome la softmax finale copre tutto
$V$, il modello può emettere un token visivo nella stessa posizione in cui
prima poteva emettere soltanto una parola. Generare un'immagine vuol dire
campionare 1.024 volte dalla stessa softmax da cui si campionano le parole, e
passare i risultati al decoder del tokenizzatore, che è l'unico componente
aggiuntivo: non servono né una testa in più né un secondo Transformer. La
simmetria discende dalla scelta del vocabolario, più che da una funzionalità
aggiunta.

`````

Lo stesso schema, cioè un codebook e un solo Transformer, si estende oltre le
immagini ferme. Emu3 {cite}`wang2024emu3`, un modello del 2024, riduce allo
stesso modo a token il testo, le immagini e i video. Per i video il
tokenizzatore comprime anche nel tempo: quattro fotogrammi consecutivi
diventano un solo gruppo di token. Senza questa compressione, un secondo di
ripresa occuperebbe tanti token quanti ne occupano le ventiquattro o trenta
fotografie che lo compongono.

Sui token così ottenuti lavora un unico Transformer, addestrato da zero con il
solo obiettivo di predire il simbolo successivo. Lo stesso modello genera e
comprende, perché nella stessa sequenza di simboli possono stare sia la
richiesta di produrre un'immagine sia una domanda su un'immagine già data. Il
video entra nello schema quasi senza modifiche, e questo mostra il punto di
forza della fusione precoce: il formato «sequenza di simboli» accoglie tutte
le modalità.

## Perché non l'hanno fatto subito

Descritta così, la fusione precoce sembra la scelta ovvia, e viene da chiedersi
perché per tanto tempo si sia seguita l'altra strada. L'idea, peraltro, è
vecchia quanto CLIP: DALL·E {cite}`ramesh2021zero`, nel 2021, elaborava già in
un unico Transformer 256 token di testo e 1.024 token d'immagine, presi da un
codebook di 8.192 voci, ma soltanto per generare immagini a partire dal
testo. Estenderla a un modello che legga e scriva entrambe le cose, in ordine
qualsiasi, ha incontrato due ostacoli.

Il primo ostacolo è economico: la fusione tardiva riusa modelli esistenti. Un
encoder visivo e un modello di linguaggio pre-addestrati sono già
disponibili, perché qualcun altro li ha addestrati a proprie spese, e il
connettore che li unisce si addestra con risorse alla portata di un laboratorio
universitario.

La fusione precoce riusa meno, perché il suo vocabolario non coincide con
quello di nessun modello esistente: in Chameleon e in Emu3 il
pre-addestramento è stato rifatto da zero, in Chameleon su migliaia di
miliardi di token.

Alcuni lavori successivi partono invece da un modello di linguaggio già
addestrato e ne estendono il vocabolario con i token visivi, come Show-o
{cite}`xie2024showo` e Liquid {cite}`wu2024liquid`; in questo modo
l'addestramento è molto più breve.

Il secondo ostacolo è che il modello a fusione precoce è più difficile da
addestrare, e non perché sia più lento, ma perché è instabile. La funzione di
perdita (*loss*), che l'addestramento deve far diminuire, a un certo punto
diverge invece di continuare a calare fino alla fine; e diverge tardi, quando
una parte importante del calcolo è già stata eseguita.

`````{tab} Elementare

Due cantanti condividono un microfono e un amplificatore, con un solo volume.
A chi ascolta interessa soltanto quale dei due si sente di più: se alzano la
voce tutti e due insieme, la canzone resta la stessa, solo più forte, e in sala
nessuno protesta.

Il primo canta piano, il secondo forte. Per farsi sentire, il primo alza un po’
la voce; allora il secondo, per non essere coperto, alza la sua, e il primo la
alza di nuovo. Nessuno dei due sbaglia, perché ciascuno cerca soltanto di farsi
sentire; il livello però continua a salire, e a un certo punto supera quello
che l'amplificatore può reggere. Il suono che esce dall'altoparlante si impasta
e gracchia, e la canzone non si riconosce più.

Nel modello a fusione precoce i due cantanti sono le due modalità, cioè
l'immagine e il testo, e l'amplificatore condiviso sono i pesi. Testo e
immagini sono di natura diversa: indovinare la prossima tessera del
mosaico è molto più difficile che indovinare un articolo determinativo, e i
numeri che le due modalità producono all'interno della rete non hanno la stessa
grandezza.

Le due modalità, però, passano per gli stessi pesi, e [ciascuna, per farsi
sentire nel risultato, tende ad aumentare un po’ i propri numeri]{.pt-matita}.
Così i numeri interni della rete crescono, lentamente, per milioni di passi, e
poiché sono memorizzati con una precisione finita, prima o poi escono
dall'intervallo in cui hanno ancora un senso: a quel punto l'addestramento
diverge.

Il rimedio è quello che adotterebbe un fonico, cioè dei limitatori in tre punti
diversi della catena. Il primo sta dove il segnale entra nell'amplificatore. Il
secondo si ripete a ogni stadio della catena: ogni stadio aggiunge qualcosa al
segnale che riceve, e il limitatore agisce su quell'aggiunta prima che si sommi
al resto. L'ultimo sta in fondo,
sul livello che va all'altoparlante, e tiene fermo il volume complessivo senza
toccare l'equilibrio fra le due voci.

`````

`````{tab} Superiore

Il meccanismo documentato nel lavoro su Chameleon {cite}`chameleon2024mixed`
parte da una proprietà in apparenza innocua della softmax, l'invarianza per
traslazione: $\mathrm{softmax}(\boldsymbol{\ell}) =
\mathrm{softmax}(\boldsymbol{\ell} + c)$, dove $\boldsymbol{\ell}$ è il vettore
dei logit e $c$ uno stesso numero sommato a tutte le sue componenti. Il
risultato della softmax, di conseguenza, non dice nulla sul livello assoluto
dei logit.

Quando i pesi sono condivisi fra modalità con statistiche diverse, ciascuna
modalità può allora «competere» con l'altra aumentando un po’ la norma delle
proprie attivazioni, senza che la funzione di perdita ne risenta. Crescono
così le norme delle query e delle chiavi e, con esse, i logit
$\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ che entrano nella softmax
dell'attenzione. Quando questi valori escono dall'intervallo in cui
l'aritmetica a precisione ridotta (bf16) rappresenta ancora qualcosa,
l'addestramento diverge.

La crescita è lenta, e per questo insidiosa: addestrando modelli piccoli il
problema non emerge. Nel lavoro citato diventa evidente soprattutto oltre gli 8
miliardi di parametri e i mille miliardi di token, e le divergenze possono
comparire anche dopo il 20-30% dell'addestramento. Colpisce però già il modello
da 7 miliardi, che senza la normalizzazione di query e chiavi diverge dopo
circa il 20% di un'epoca.

Il problema si controlla con due accorgimenti, entrambi di normalizzazione. Il
primo è la **normalizzazione di query e chiavi** (*query-key normalization*),
che normalizza $\mathbf{Q}$ e $\mathbf{K}$ *prima* del prodotto scalare,

$$
\mathrm{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(
\frac{\mathrm{LN}(\mathbf{Q})\,\mathrm{LN}(\mathbf{K})^{\top}}{\sqrt{d_k}}\right) \mathbf{V},
$$

dove $\mathrm{LN}$ è la layer normalization, $d_k$ la dimensione delle chiavi,
e $\mathbf{V}$ indica qui i valori dell'attenzione (il grassetto li distingue
dal vocabolario $V$ del modello). In questo modo i logit dell'attenzione non
dipendono più dalla scala delle attivazioni, e la loro crescita viene limitata
all'origine.

Il secondo accorgimento riguarda la posizione delle normalizzazioni nel blocco.
Nella consueta disposizione *pre-norm* il flusso residuo riceve l'uscita non
normalizzata del sotto-strato,
$\mathbf{x} \leftarrow \mathbf{x} + F(\mathrm{LN}(\mathbf{x}))$, e nulla
impedisce alla norma di $\mathbf{x}$ di crescere strato dopo strato. Se invece
la normalizzazione si sposta a valle,
$\mathbf{x} \leftarrow \mathbf{x} + \mathrm{LN}(F(\mathbf{x}))$, ciò che si
somma al flusso residuo ha sempre una scala controllata.

Nel lavoro citato la normalizzazione di query e chiavi serve a entrambi i
modelli. A quello da 7 miliardi di parametri basta affiancarle il dropout,
mentre quello da 34 miliardi richiede anche la nuova disposizione delle
normalizzazioni, che non si combina bene con il dropout e finisce per
sostituirlo.

Resta l'ultima softmax, quella sul vocabolario, dove la stessa invarianza per
traslazione permette ai logit di salire tutti insieme (in un modello di solo
testo il fenomeno ha già un nome, *logit drift*). In questo punto si aggiunge
alla perdita un termine $10^{-5}\log^2 Z$, dove $Z$ è la funzione di
partizione della softmax, cioè la somma degli esponenziali dei logit. Il
termine non modifica le probabilità, che non dipendono dal livello assoluto
dei logit, ma toglie al modello la libertà di farlo crescere.

Il fenomeno non riguarda soltanto la multimodalità: [quando più sorgenti
eterogenee condividono gli stessi parametri, la competizione fra di esse si
scarica sulle norme]{.pt-matita}, e la stabilità va difesa nei punti in
cui quelle norme entrano in una softmax, che non dà segni della loro crescita
finché non è troppo tardi.

`````

La fusione precoce ha poi un costo di natura diversa, che nessuno dei rimedi
contro l'instabilità può eliminare: la quantizzazione perde informazione.
L'encoder della fusione tardiva consegna vettori continui, mentre il
tokenizzatore della fusione precoce sostituisce ciascun vettore con il
prototipo più vicino, e la differenza non si può recuperare in nessun punto
successivo della catena.

Con i parametri del tokenizzatore di Chameleon, ogni patch di $16 \times 16$
pixel, cioè 768 byte di colori, diventa uno fra 8.192 simboli: si conserva la
struttura d'insieme, ma non il tratto sottile. Il caso peggiore è il testo
contenuto nell'immagine, perché un carattere di un documento fotografato sta
alla scala di dettaglio che la quantizzazione cancella. Il lavoro su
Chameleon indica questo limite come la debolezza principale del proprio
tokenizzatore, quella che riduce le prestazioni nei compiti di OCR
{cite}`chameleon2024mixed`.

## Due obiettivi, un modello solo

La ragione principale per adottare la fusione precoce è fare dell'immagine
qualcosa che il modello possa emettere, e non soltanto leggere. Questo
obiettivo, però, non obbliga a usare simboli discreti. La diffusione, ad
esempio, genera un'immagine in un altro modo, senza vocabolari: parte da rumore
gaussiano e ne toglie un po’ a ogni passo, come descrive il {doc}`capitolo sui
modelli di diffusione </ModelliDiffusione/overview>`.

Del resto, già un modello di comprensione aveva mostrato che una fusione
precoce non deve essere per forza discreta. Fuyu-8B {cite}`bavishi2023fuyu`,
del 2023, è un decoder senza encoder visivo, in cui le patch vengono proiettate
linearmente nel primo strato e lette in ordine raster, a risoluzione
arbitraria: è una fusione precoce senza codebook, anche se il modello non
genera immagini.

Transfusion {cite}`zhou2024transfusion` applica la stessa idea alla
generazione: un solo Transformer e un solo insieme di parametri, ma due
obiettivi diversi a seconda del tipo di token che il modello sta elaborando.
Sul testo l'obiettivo è la consueta predizione del token successivo;
sull'immagine è la diffusione. Non ci sono né codebook né
arrotondamento: le patch restano vettori continui, e il modello impara a
stimare il rumore da togliere. Per l'esattezza, le patch non sono quelle
grezze, ma una loro versione più compatta preparata a parte, come avviene in
quasi tutti i generatori di immagini.

`````{tab} Elementare

Una persona che sa sia scrivere sia dipingere non usa la stessa tecnica per le
due cose, e non c'è ragione di obbligarla a farlo. Scrive il testo da sinistra
a destra, una parola dopo l'altra, e mentre sceglie una parola può rileggere
soltanto quelle già scritte, perché le successive non esistono ancora. Con il
quadro procede in un altro modo: lo abbozza tutto insieme e poi ci ripassa
sopra, e mentre ritocca l'angolo in alto a sinistra guarda anche quello in
basso a destra, perché sono già lì tutti e due e devono accordarsi fra loro.

Il modello riproduce questa stessa differenza. Quando elabora le parole, ogni
posizione guarda soltanto all'indietro; quando elabora i pezzi di
un'immagine, all'interno di quel blocco ogni pezzo guarda tutti gli altri,
avanti e indietro, perché non c'è un verso di lettura da rispettare. In questo
modo cade l'obiezione sull'ordine arbitrario, riga per riga, in cui veniva
letto il mosaico.

Quando nel foglio arriva il punto in cui serve un disegno, chi scrive posa la
penna e apre un riquadro; abbozza il disegno e lo rifinisce tenendo conto di
ciò che ha scritto fino a quel momento, poi chiude il riquadro e riprende a
scrivere dalla riga successiva. Le due tecniche non stanno in due teste
separate: [a scrivere e a dipingere si allena la stessa mano, e sono diversi
soltanto gli strumenti, la penna e il pennello]{.pt-matita}.

Il vantaggio pratico è immediato: siccome l'immagine non viene mai arrotondata
a un catalogo di tessere, il dettaglio fine non va perso in partenza. Inoltre,
almeno in linea di principio, un disegno non viene più trattato come se fosse
una frase.

`````

`````{tab} Superiore

La costruzione poggia su due meccanismi.

**L'attenzione mista.** La maschera è causale fra i token di testo, come in
qualunque decoder, ma bidirezionale all'interno di ciascun blocco immagine: le
patch della stessa immagine si vedono tutte a vicenda, mentre del testo vedono
soltanto la parte che le precede. La ragione è che l'ordine raster è un
artificio: gli elementi di un'immagine sono compresenti, e non successivi, e
imporre loro una causalità è un vincolo privo di giustificazione.

**I due obiettivi.** La perdita somma l'obiettivo dei modelli di linguaggio e
quello dei modelli di diffusione, uno per il testo e uno per l'immagine,

$$
\mathcal{L} = \mathcal{L}_{\text{LM}} + \lambda\, \mathcal{L}_{\text{DDPM}},
$$

dove $\mathcal{L}_{\text{LM}}$ è la cross-entropia sul token successivo,
calcolata sulle sole posizioni testuali, e $\mathcal{L}_{\text{DDPM}}$ è
l'errore quadratico sul rumore stimato, calcolato sulle sole posizioni visive;
$\lambda$ pesa il secondo termine rispetto al primo, e nel lavoro originale
vale $\lambda = 5$. Il secondo termine è l'errore
$\mathbb{E}\lVert \epsilon - \epsilon_\theta(\mathbf{x}_t, t) \rVert^2$ che il
capitolo sulla diffusione deriverà per esteso: $\epsilon$ è il rumore
effettivamente aggiunto, $\epsilon_\theta$ il rumore che il modello stima di
dover togliere, e questo $t$ è il livello di rumore, non la posizione nella
sequenza.

Si noti che [le due perdite non riguardano parametri diversi: attraversano gli
stessi strati, e ogni peso del Transformer riceve gradienti da
entrambe]{.pt-matita}. Sono specifici di una modalità soltanto i moduli agli
estremi, cioè l'embedding dei token di testo da una parte e, dall'altra, i
pochi strati che trasformano le patch latenti in vettori del Transformer e
viceversa: è il minimo indispensabile per far entrare due tipi di dato nella
stessa sequenza.

In generazione il modello alterna due regimi e passa dall'uno all'altro senza
interventi esterni. Campiona parole finché non emette il simbolo speciale che
apre un'immagine; a quel punto accoda un blocco di patch di puro rumore ed
esegue su quel blocco il ciclo di denoising descritto nel capitolo sulla
diffusione; tutto il testo precedente fa da condizionamento, attraverso
l'attenzione. Infine chiude il blocco e torna a scrivere parole.

`````

La maschera di attenzione, cioè la regola che stabilisce quale posizione può
guardare quale altra, è l'unico componente nuovo, e si scrive in poche righe.
Costruiamola per una sequenza di nove posizioni: tre token di testo, un blocco
immagine di quattro patch e altri due token di testo. Nell'uscita, `X` indica
che l'attenzione è permessa e `.` che è vietata.

```python
import numpy as np

def maschera_mista(segmenti):
    """Maschera di attenzione per una sequenza mista di testo e immagini.

    segmenti: lista di coppie (tipo, lunghezza), con tipo "testo" o "immagine".
    Restituisce una matrice booleana: consentito[i, j] e' True se la posizione
    i puo' guardare la posizione j."""
    tipi, blocchi = [], []
    for indice, (tipo, lunghezza) in enumerate(segmenti):
        tipi.extend([tipo] * lunghezza)        # tipo di ogni posizione
        blocchi.extend([indice] * lunghezza)   # a quale segmento appartiene
    n = len(tipi)
    blocchi = np.array(blocchi)
    e_immagine = np.array([t == "immagine" for t in tipi])

    consentito = np.tril(np.ones((n, n), dtype=bool))     # causale: j <= i
    stesso_blocco = blocchi[:, None] == blocchi[None, :]
    dentro_immagine = stesso_blocco & e_immagine[:, None] & e_immagine[None, :]
    return consentito | dentro_immagine    # nel blocco immagine, anche avanti


m = maschera_mista([("testo", 3), ("immagine", 4), ("testo", 2)])
for riga in m:
    print("".join("X" if v else "." for v in riga))
```

```text
X........
XX.......
XXX......
XXXXXXX..
XXXXXXX..
XXXXXXX..
XXXXXXX..
XXXXXXXX.
XXXXXXXXX
```

Le prime tre righe e le ultime due seguono la regola consueta per le parole,
cioè la maschera causale: ogni posizione guarda soltanto all'indietro. Le
quattro righe centrali corrispondono al blocco immagine: ciascuna vede tutte e
quattro le patch, comprese quelle che vengono dopo, e tutto il testo che le
precede. Nessuna riga di testo, invece, guarda in avanti.

In PyTorch questa matrice si passa a `nn.MultiheadAttention` come
`attn_mask`, tenendo presente che in quella funzione la convenzione è
rovesciata: per una maschera booleana, `True` significa *vietato*, per cui si
passa `torch.from_numpy(~m)`. Con `F.scaled_dot_product_attention`, invece,
`True` significa *consentito*, e si passa `m` così com'è. Le due funzioni
della stessa libreria usano dunque convenzioni opposte, e chi le confonde non
riceve alcun avviso.

## Quando serve un vocabolario comune

Nessuna delle tre soluzioni (il connettore, il vocabolario comune e il modello
con due obiettivi) rende superate le altre: fra loro si sceglie in base al
meccanismo, cioè a ciò che ciascuna permette di fare.

Se il compito è capire (descrivere una foto, rispondere a domande su un
grafico, leggere un documento), la fusione tardiva è la scelta ragionevole, e
continua a esserlo, perché riusa due modelli già addestrati, evita
l'arrotondamento al codebook e richiede soltanto un connettore. [Quando basta
la bocca, sostenere il costo della mano è una cattiva scelta di
progetto]{.pt-matita}.

Se il compito è produrre immagini e testo all'interno dello stesso sistema, o
addirittura alternarli (una risposta che contiene un diagramma, un disegno
corretto alla luce di quanto detto due paragrafi prima), la strada del
connettore richiede due modelli, uno che comprende e uno che disegna, e un
passaggio di consegne fra i due. Quel passaggio è fatto di parole, ed è il
punto in cui l'informazione si perde. Un vocabolario comune, o un modello con
due obiettivi, tiene invece tutto in un unico contesto.

La scelta fra queste strade resta aperta, e i sistemi reali sono spesso ibridi:
un encoder continuo serve a capire, un decoder generativo a produrre, e i due
convivono nello stesso prodotto. L'argomento a favore della fusione precoce non
è che generi meglio, perché su questo punto un confronto fra sistemi ha poco
senso e invecchia in fretta. L'argomento è che la condivisione dei parametri
*dovrebbe* produrre un trasferimento fra le due direzioni, cioè fra capire e
generare.

Imparare a disegnare un gatto, ad esempio, dovrebbe aiutare a riconoscerlo,
perché per generarlo bisogna sapere com'è fatto. Per descriverlo, invece,
spesso basta indovinare ciò che di solito si scrive sotto una foto del genere,
cioè parlare della fotografia senza averla guardata: è il problema che
l’{doc}`apertura del capitolo </VisioneLinguaggio/overview>` ha chiamato
allucinazione visiva.

L'esperimento che deciderebbe la questione ha allora questa forma: a parità di
parametri, di dati e di calcolo, la capacità di *capire* di un modello a
fusione precoce migliora quando gli si insegna anche a *generare*? Se la
risposta è sì, il vocabolario comune è un modo di imparare meglio, e non una
comodità di architettura, e giustifica il costo di estendere e riaddestrare il
modello. Se invece le due capacità si limitano a convivere senza aiutarsi, la
fusione precoce resta una scelta di ingegneria, giustificata quando serve un
solo sistema al posto di due, e il connettore continuerà a prevalere per una
ragione semplice: è più economico.

I risultati disponibili nel 2024 vanno in direzioni diverse, e nessuno di essi
è quel confronto a parità di condizioni. Secondo Liquid {cite}`wu2024liquid`,
in uno spazio di token unificato generazione e comprensione si rafforzano a
vicenda, e il calo dovuto all'addestramento congiunto diminuisce al crescere
del modello. Janus {cite}`wu2024janus`, invece, osserva un conflitto fra i due
compiti quando condividono lo stesso encoder visivo, e per questo separa i due
percorsi di codifica, mantenendo un solo Transformer.

Che l'immagine entri come simboli o come vettori continui, il numero delle
patch resta comunque un vincolo, perché ogni patch occupa un posto nella
sequenza. La sezione {doc}`Il costo del dettaglio
</VisioneLinguaggio/risoluzione-e-dettaglio>` mostra che il problema si
sposta, ma non sparisce, nemmeno con gli encoder continui.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il modello con l'occhio innestato ha una bocca in uscita, ma nessuna mano.
  L'immagine può entrare, mentre ciò che esce viene
  scelto da un elenco fatto soltanto di parole: il modello non disegna perché
  non ha simboli con cui farlo.
- Il mosaicista con il suo catalogo dà all'immagine dei simboli propri: divide
  la foto in tessere, per ognuna sceglie dal catalogo di 8.192 campioni quello
  che le somiglia di più, e della foto resta una lista di numeri di catalogo.
  Da quel momento disegnare e scrivere sono la stessa operazione.
- Le due redazioni sono le due fusioni, tardiva e precoce. Nella prima il
  fotografo passa un foglietto al redattore ed esce di scena, e il giornale che
  ne risulta è sempre e soltanto un testo. Nella seconda c'è una cassa
  tipografica in cui le lettere e i campioni stanno in caselle vicine, e il
  compositore li prende allo stesso modo: quella redazione può produrre anche
  un'immagine.
- La seconda strada richiede un doppio sforzo. Bisogna rifare buona parte della
  formazione, spesso da capo, e i due cantanti con un solo amplificatore alzano
  la voce a turno, finché il suono che esce si impasta e gracchia. Il rimedio
  sono dei limitatori in tre punti della catena: impediscono alle due voci di
  salire troppo, senza toccare l'equilibrio fra loro.
- Arrotondare fa perdere informazione: il campione scelto dal catalogo non è
  mai identico alla tessera vera, e la differenza non si recupera più. Il primo
  a sparire è il dettaglio sottile, e il caso peggiore è il testo scritto
  dentro una fotografia.
- Esiste anche una via di mezzo: una macchina sola che scrive da sinistra a
  destra e dipinge tutto insieme, con due tecniche diverse per le due cose e
  senza arrotondamenti. La regola sta nella maschera di attenzione, la tabella
  di `X` e di punti: le parole guardano soltanto all'indietro, mentre le
  tessere della stessa immagine si guardano tutte fra loro, perché una
  fotografia non ha un verso di lettura.
- La domanda aperta non è quale soluzione disegni meglio, ma se imparare a
  disegnare aiuti a capire. Se la risposta è sì, il vocabolario comune
  giustifica il suo costo; se è no, prevale l'innesto, che è più economico.
  I primi risultati, del 2024, non sono concordi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un modello che innesta un encoder visivo su un modello di linguaggio
  {cite}`liu2023visual` è asimmetrico: l'immagine è una condizione, e la
  softmax finale copre solo il vocabolario del testo. Il modello non può
  generare immagini, perché non dispone di simboli che le rappresentino.
- La quantizzazione vettoriale del VQ-VAE {cite}`oord2017neural`, la stessa
  che i codec neurali useranno per il suono, fornisce all'immagine i suoi
  simboli: un codebook di prototipi, e come token l'indice del prototipo più
  vicino. Con un codebook da 8.192 voci, un'immagine $512 \times 512$ diventa
  una sequenza di 1.024 token da 13 bit.
- La fusione tardiva, connettori compresi, combina le rappresentazioni di due
  encoder addestrati separatamente, dopo che ciascuna è stata costruita; la
  fusione precoce usa un vocabolario unico all'ingresso, con un solo
  Transformer e un solo obiettivo autoregressivo {cite}`chameleon2024mixed`,
  esteso al video da {cite}`wang2024emu3`. Soltanto la seconda genera
  immagini, perché la simmetria sta nel vocabolario.
- La fusione precoce comporta due oneri. Il pre-addestramento va rifatto da
  zero, o almeno esteso partendo da un modello di linguaggio
  {cite}`xie2024showo`, una strada che lo accorcia molto senza evitarlo;
  inoltre, con pesi condivisi fra modalità dalle
  statistiche diverse, le norme crescono finché i logit dell'attenzione escono
  dall'intervallo in cui l'aritmetica a precisione ridotta ha ancora senso. La
  stabilità si difende normalizzando query e chiavi prima del prodotto
  scalare, spostando le normalizzazioni a valle dei sotto-strati e frenando con
  un termine di perdita la deriva dei logit finali.
- La quantizzazione perde informazione: ogni patch di $16 \times 16$ pixel
  diventa uno fra 8.192 simboli, e il dettaglio fine (il testo dentro una foto)
  è il primo a sparire. Il collasso del codebook si contrasta con la
  ricollocazione dei prototipi inutilizzati o con la quantizzazione scalare su
  griglia fissa.
- Una fusione precoce non è necessariamente discreta: Fuyu-8B
  {cite}`bavishi2023fuyu` proietta le patch nel primo strato. Transfusion
  {cite}`zhou2024transfusion` usa un solo modello con due obiettivi,
  autoregressivo sul testo e di diffusione sull'immagine, e un'attenzione
  mista: causale fra le parole, bidirezionale all'interno del blocco immagine,
  perché un'immagine non ha un ordine di lettura.
- La domanda aperta non è quale architettura generi meglio, ma se la
  condivisione dei parametri produca un trasferimento fra capire e generare.
  Se sì, il vocabolario comune giustifica il suo costo; se no, l'innesto
  prevale perché è più economico. I risultati del 2024 vanno in direzioni
  opposte {cite}`wu2024liquid`, {cite}`wu2024janus`.
```

`````
