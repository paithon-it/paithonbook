---
titolo_ricerca: "Codec neurali audio: il suono come token"
descrizione: "Come comprimere il suono in simboli discreti con un codec neurale:
  vector quantization, residual vector quantization e un esempio in miniatura."
---
# Il suono come token: i codec neurali

Un modello di linguaggio genera il testo un simbolo alla volta, e per generare
il suono allo stesso modo serve un alfabeto finito, di dimensione ragionevole.
Il testo dispone già dell'alfabeto della lingua, una ventina di lettere.
L'audio, nella forma in cui lo conserva un computer, ne ha invece uno inadatto:
ogni campione è misurato su 65.536 livelli (a 16 bit sono $2^{16}$), cioè su un
alfabeto con troppe lettere, e troppo vicine fra loro. Un alfabeto adatto va
quindi costruito, e a costruirlo sono i **codec neurali** (*neural audio
codec*): comprimono l'onda in una sequenza di indici, presi da un elenco
appreso, e da quegli indici sanno ricostruire il suono.

## Comprimere imparando

La parola *codec* non è nuova. Ogni volta che ascolti un brano in streaming o
salvi un messaggio vocale, un codec ha ridotto l'audio a una frazione della sua
dimensione originale. Il più noto è l’MP3, il cui progetto fu completato nel
1992 e pubblicato come standard ISO l'anno dopo. L’MP3 comprime eliminando ciò
che l'orecchio non percepisce. Si basa su un modello psicoacustico, cioè su un
insieme di regole fisse scritte a mano da ingegneri, che stabilisce quali
frequenze sono mascherate da altre e si possono quindi scartare. Il risultato
è eccellente, ma le regole restano quelle scritte in partenza: non si imparano
dai dati e non si adattano a essi.

Un codec neurale segue la strada opposta: invece di scrivere le regole a mano,
le fa imparare a una rete. La rete ha una struttura detta **autoencoder**,
composta da due parti. La prima è un *encoder* $E$, che comprime l'ingresso
$\mathbf{x}$ in un vettore molto più piccolo, $\mathbf{z} = E(\mathbf{x})$; la
seconda è un *decoder* $D$, che a partire da $\mathbf{z}$ cerca di ricostruire
l'originale, $\hat{\mathbf{x}} = D(\mathbf{z})$. Le due parti si addestrano
*insieme*, con un unico obiettivo: minimizzare una perdita $\mathcal{L}$ che
misura quanto la ricostruzione $\hat{\mathbf{x}}$ si discosta dall'ingresso
$\mathbf{x}$.

Questa struttura vale per qualunque cosa si voglia comprimere, non solo per il
suono. La sezione {doc}`Comprimere e
ricostruire </ModelliLatenti/comprimere-e-ricostruire>` la riprenderà per le
immagini, aggiungendole l'unico elemento che le manca per servire anche a
*generare*.

```{figure} ../figures/autoencoder-comprimere-per-capire.svg
:name: fig-autoencoder-clessidra
:alt: "Schema a clessidra: l'ingresso attraversa l'encoder, che lo restringe progressivamente fino a uno spazio latente molto più piccolo; da lì il decoder lo riespande fino a ricostruire un'uscita della stessa forma dell'ingresso. La strozzatura centrale è il punto più stretto della figura."
:width: 88%

La strozzatura decide il compito della rete: se l'uscita deve somigliare
all'ingresso ma in mezzo c'è un collo molto più stretto, la rete è costretta a
tenere solo ciò che serve a ricostruirlo.
```

La forma della {numref}`fig-autoencoder-clessidra` è comune a ogni compressione
appresa, e tutto ciò che vi si aggiunge in seguito serve a restringere il collo
centrale e a imporgli una struttura. Le etichette del disegno sono in inglese,
come nel codice: l’*input* è ciò che entra, l’*encoder* restringe, il
*bottleneck* è la strozzatura, il *decoder* riespande e l’*output* è ciò che
esce.

Il vettore $\mathbf{z}$ che attraversa la strozzatura si chiama **latente**,
cioè nascosto. È una variabile interna del modello, che nessuno osserva né
sceglie e che, esaminata da sola, non dice niente; contiene però quanto basta
per ricostruire un suono che possa passare per l'originale. Una sequenza di
numeri si può sempre pensare come un punto in uno spazio con tante dimensioni
quanti sono i numeri; per questo l'insieme di tutti i latenti possibili prende
il nome di **spazio latente**: comprende tutti i riassunti che
la rete potrebbe produrre, non soltanto quelli che ha già prodotto. Il termine
ricompare ogni volta che un modello preferisce lavorare sulla versione
compressa dei dati invece che sui dati stessi.

I numeri del disegno, $784 \to 128 \to 32$, si riferiscono alle immagini, dove
lo schema si vede meglio: una cifra scritta a mano di $28 \times 28$ pixel, cioè
784 numeri, viene compressa in 32 numeri e poi ricostruita. Per l'audio gli
ordini di grandezza sono quelli di EnCodec, il codec che useremo come esempio.
Un secondo di suono campionato 24.000 volte entra nell'encoder come una
sequenza di 24.000 numeri, ed esce dalla strozzatura come 75 latenti, uno ogni
320 campioni. Ogni latente è un vettore di 128 numeri, per un totale di 9.600
numeri: la strozzatura, da sola, riduce i dati di appena due volte e mezzo. La
compressione vera arriva dopo, quando ogni latente viene sostituito da pochi
numeri interi.

`````{tab} Elementare

Per far stare il bagaglio in una valigia piccola ci sono due modi. Il primo è
seguire una lista di regole stampata sul coperchio: «togli sempre il
beauty-case, arrotola le magliette, lascia a casa il terzo paio di scarpe». La
lista è la stessa per tutti e non cambia mai: è l'MP3.

Il secondo modo è imparare *facendo*, un viaggio dopo l'altro. Chiudi la
valigia, all'arrivo la riapri e guardi che cosa si è sgualcito, e la volta
successiva sistemi meglio quelle cose. Dopo mille viaggi hai un metodo tuo,
adatto al tuo bagaglio, che nessuno ti ha dettato. Il codec neurale fa la
valigia in questo secondo modo: nessuno gli dice *che cosa* togliere, ed è lui
a scoprirlo, cercando di far tornare a casa la valigia il più intatta
possibile.

A giudicare il risultato, però, non sei soltanto tu. A casa c'è una persona che
non sa se durante il viaggio hai disfatto e rifatto la valigia, o se è arrivata
come l'avevi chiusa alla partenza. Cerca di capirlo guardando le pieghe: molte
pieghe piccole e sparse le sembrano naturali, una piega sola nel posto
sbagliato la insospettisce subito. Tu impari allora a rifare la valigia in modo
che quella persona non se ne accorga: non identica a quella di partenza, ma
senza una piega che ti tradisca. Anche il codec ha accanto un giudice di questo
tipo, una seconda rete che cerca di distinguere il suono ricostruito da quello
vero.

Comprimere bene, però, lo sa fare già l’MP3, e la vera novità del codec neurale
è un'altra: il riassunto compatto che la rete ha imparato si può arrotondare a
un piccolo insieme di valori tipici, e ogni valore tipico si indica con un
simbolo, cioè con un numero intero. [Questo arrotondamento è il ponte che
cercavamo fra l'onda continua e l'alfabeto]{.pt-matita}.

`````

`````{tab} Superiore

Un codec neurale è un autoencoder addestrato alla ricostruzione. L'encoder $E$
mappa la forma d'onda $\mathbf{x}$ in una sequenza di vettori latenti
$\mathbf{Z} = E(\mathbf{x})$, con una frequenza di frame molto più bassa della
frequenza di campionamento. L'encoder è infatti una pila di convoluzioni con
passi $s_1, \dots, s_B$: produce un vettore ogni $\prod_j s_j$ campioni, e
quindi lavora alla frequenza $f_r = f_s / \prod_j s_j$. Ad esempio, SoundStream
ed EnCodec usano i passi $(2, 4, 5, 8)$, il cui prodotto è $320$: con la stessa
architettura, $f_r$ vale $75$ Hz a $24$ kHz e $150$ Hz a $48$ kHz. Il decoder
$D$ ricostruisce $\hat{\mathbf{x}} = D(\mathbf{Z})$ con le convoluzioni
trasposte corrispondenti.

L'obiettivo di addestramento combina errori calcolati sulla forma d'onda e
sullo spettro con il giudizio di un discriminatore in stile GAN, cioè di una
seconda rete che valuta l'audio ricostruito. Grazie al discriminatore,
$\hat{\mathbf{x}}$ non deve soltanto minimizzare l'errore medio, ma anche
suonare realistico. In EnCodec {cite}`defossez2023high` la perdita complessiva
di encoder, quantizzatore e decoder è

$$
\mathcal{L}_G = \lambda_t\,\ell_t + \lambda_s\,\ell_s + \lambda_g\,\ell_g
+ \lambda_{\mathrm{feat}}\,\ell_{\mathrm{feat}} + \lambda_w\,\ell_w ,
$$

dove $\ell_t = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_1$ è l'errore sulla
forma d'onda; $\ell_s$ è una somma di errori in norma $1$ e in norma $2$ fra gli
spettrogrammi mel di $\mathbf{x}$ e di $\hat{\mathbf{x}}$, calcolati a più scale
(con finestre da $2^5$ a $2^{11}$ campioni); $\ell_g$ è la perdita avversaria,
nella forma *hinge*, rispetto a discriminatori che operano sulla STFT a cinque
scale; $\ell_{\mathrm{feat}}$ è un termine di *feature matching* sulle
attivazioni interne degli stessi discriminatori; $\ell_w$, infine, è la
*commitment loss*, che verrà definita con la quantizzazione vettoriale. Un
*loss balancer* normalizza poi i gradienti dei termini che dipendono
dall'uscita del modello, cioè di tutti tranne la *commitment loss*, in modo che
ciascuno dei loro $\lambda_i$ fissi la frazione del gradiente complessivo che
spetta al termine corrispondente. Senza questa normalizzazione il peso
effettivo di ogni termine dipenderebbe dalla scala naturale del suo gradiente,
e quella dei gradienti dei discriminatori varia molto.

Fin qui la rappresentazione compressa è continua: ogni $\mathbf{z}$ è un
vettore di numeri reali. [Ciò che ci interessa è renderla discreta, sostituendo
ogni vettore latente con un simbolo preso da un insieme finito]{.pt-matita}. Il
passaggio al discreto trasforma un compressore in un *tokenizzatore* del suono,
e rende possibile applicare all'audio i modelli di linguaggio. Lo realizza la
quantizzazione, prima con un solo codebook e poi con una cascata di codebook.

`````

## Vector quantization: dal continuo al discreto

Il latente che esce dall'encoder è ancora fatto di numeri reali, che possono
assumere qualunque valore, mentre a un modello di linguaggio serve un elenco
finito di simboli, come le lettere. Bisogna quindi passare dal continuo al
discreto, e lo strumento che compie questo passaggio è la **quantizzazione
vettoriale** (*vector quantization*, VQ). È già comparsa, applicata ai pixel,
nella {doc}`sezione sul vocabolario
unico </VisioneLinguaggio/fusione-precoce-tardiva>`: si fissa un codebook, cioè
un elenco di prototipi, e di ogni vettore si conserva soltanto l'indice del
prototipo più vicino. Nelle reti neurali di oggi la si usa nella forma
addestrabile del VQ-VAE, proposto da van den Oord, Vinyals e Kavukcuoglu nel
2017 {cite}`oord2017neural`. Qui la
applichiamo al suono e la portiamo poi a più livelli in cascata, che per le
immagini non erano necessari.

`````{tab} Elementare

Sedici colori bastano per una fotografia che ne aveva milioni. I sedici colori
non si estraggono a caso: si esaminano molte fotografie, si tengono i colori che
compaiono più spesso, e quella tavolozza resta poi la stessa per tutte le foto.
Per ogni pixel scegli il colore della tavolozza che gli somiglia di più e lo
metti al posto di quello originale: la foto diventa un po’ più «a blocchi», ma
la riconosci ancora.

L'idea decisiva viene subito dopo: per ogni pixel, invece dei suoi tre numeri
di colore, salvi un numero solo, la *posizione* del colore nella tavolozza, da
0 a 15. Poiché conosci già la tavolozza, ti basta l'indice. Quanti colori
tenere è un compromesso. Con quattro la foto si sfalda e i volti diventano
macchie; con mille torna quasi perfetta, ma la posizione da scrivere è un
numero più lungo, e va scritta per ogni pixel.

La quantizzazione vettoriale fa la stessa cosa con i pezzetti di suono che
escono dall'encoder: ognuno è un piccolo gruppo di numeri, come un colore è un
gruppo di tre numeri. Qui la tavolozza si chiama **codebook** ed è un elenco di
pezzetti tipici, i *prototipi*. Ogni pezzetto di audio uscito dall'encoder
viene sostituito dal prototipo più simile, e di esso si conserva soltanto la
posizione nell'elenco. [Quella posizione è il token, cioè il simbolo del nostro
alfabeto sonoro]{.pt-matita}. Sostituire un elemento qualsiasi con il più
vicino fra quelli di un elenco prestabilito si dice **quantizzare**, cioè
arrotondare.

`````

`````{tab} Superiore

Sia $\mathcal{C} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ un codebook di $K$
vettori-prototipo, appresi durante l'addestramento. Dato un vettore latente
$\mathbf{z}$ prodotto dall'encoder, la quantizzazione sceglie il prototipo più
vicino (in norma euclidea) e ne restituisce l’indice:

$$
k^\star = \arg\min_{k \in \{1,\dots,K\}} \lVert \mathbf{z} - \mathbf{e}_k \rVert^2,
\qquad q(\mathbf{z}) = \mathbf{e}_{k^\star},
$$

dove $q(\mathbf{z})$ è il vettore quantizzato e $k^\star$ è il token, un intero
in $\{1, \dots, K\}$. [Dopo la quantizzazione l'audio è rappresentato da una
sequenza di interi invece che da una sequenza di vettori reali, esattamente
come un testo tokenizzato]{.pt-matita}.

L'operazione $\arg\min$ non è differenziabile, e quindi il gradiente non
potrebbe attraversare la quantizzazione. Il VQ-VAE {cite}`oord2017neural`
aggira l'ostacolo con lo **straight-through estimator**: il gradiente del
decoder viene copiato senza modifiche sull'uscita dell'encoder, come se $q$
fosse l'identità. A questo meccanismo si aggiungono due termini quadratici. Il
primo è la *codebook loss* $\lVert \mathrm{sg}[\mathbf{z}] -
\mathbf{e}_{k^\star} \rVert^2$, che avvicina il prototipo scelto ai latenti che
lo hanno scelto. È l'unico termine da cui il codebook impara, perché lo
straight-through scavalca il prototipo e dalla perdita di ricostruzione non gli
arriva alcun gradiente. Il secondo è la *commitment loss* $\beta \lVert
\mathbf{z} - \mathrm{sg}[\mathbf{e}_{k^\star}] \rVert^2$, che avvicina i
latenti ai prototipi. Qui $\mathrm{sg}$ indica lo *stop-gradient*, e la
direzione in cui ciascun termine sposta i vettori dipende soltanto da quale dei
due membri sta sotto lo stop-gradient.

Sommati alla perdita di ricostruzione, i due termini danno la perdita completa
del VQ-VAE (con $\beta = 0{,}25$), già scritta nella sezione sul vocabolario
unico. Nel codice lo straight-through richiede una riga sola,
$\mathbf{z}_q = \mathbf{z} + \mathrm{sg}[\mathbf{e}_{k^\star} - \mathbf{z}]$,
che nel passo in avanti vale $\mathbf{e}_{k^\star}$ e nel passo all'indietro ha
come derivata rispetto a $\mathbf{z}$ l'identità. Molte implementazioni
sostituiscono la codebook loss con una media mobile esponenziale, che esprime
la stessa idea in modo più stabile: è una regola simile a quella del k-means,
che sposta ogni prototipo verso la media dei latenti che lo hanno scelto.

Resta il compromesso di fondo: un codebook grande ($K$ alto) ricostruisce
meglio ma richiede più bit per token, mentre uno piccolo comprime di più ma
perde fedeltà.

`````

Un esempio molto piccolo basta a mostrare tutto il meccanismo. Il codebook ha
soltanto quattro prototipi, e ogni latente è descritto da due soli numeri
invece che da centinaia, in modo che si possa scrivere su una riga. Fra
parentesi i due numeri sono separati da un punto e virgola, perché la virgola
serve già a separare i decimali.

$$
\mathbf{e}_1 = (0;\ 0),\quad \mathbf{e}_2 = (1;\ 0),\quad
\mathbf{e}_3 = (0;\ 1),\quad \mathbf{e}_4 = (1;\ 1).
$$

Vogliamo quantizzare il latente $\mathbf{z} = (0{,}8;\ 0{,}1)$, cioè il vettore
che ha $0{,}8$ come prima componente e $0{,}1$ come seconda.

Calcoliamo la distanza quadratica del latente da ciascun prototipo. La
notazione $\lVert\,\cdot\,\rVert^2$ indica questo calcolo: per ciascuna
delle due componenti si fa la differenza e la si eleva al quadrato, poi si
sommano i due quadrati. Per $\mathbf{e}_1 = (0;\ 0)$ si ottiene
$(0{,}8-0)^2 + (0{,}1-0)^2 = 0{,}64 + 0{,}01 = 0{,}65$; per
$\mathbf{e}_2 = (1;\ 0)$ si ottiene invece
$(0{,}8-1)^2 + (0{,}1-0)^2 = 0{,}04 + 0{,}01 = 0{,}05$, un valore molto più
piccolo. Le distanze dagli altri due prototipi si calcolano allo stesso modo:

$$
\lVert \mathbf{z} - \mathbf{e}_1\rVert^2 = 0{,}65,\quad
\lVert \mathbf{z} - \mathbf{e}_2\rVert^2 = 0{,}05,\quad
\lVert \mathbf{z} - \mathbf{e}_3\rVert^2 = 1{,}45,\quad
\lVert \mathbf{z} - \mathbf{e}_4\rVert^2 = 0{,}85.
$$

Il prototipo più vicino è $\mathbf{e}_2$: il token è quindi 2, e il latente
arrotondato è $(1;\ 0)$. Ripetiamo il calcolo con un secondo latente,
$\mathbf{u} = (0{,}2;\ 0{,}9)$: le distanze dai quattro prototipi sono
$0{,}85$, $1{,}45$, $0{,}05$ e $0{,}65$, il più vicino è $\mathbf{e}_3$ e il
token è 3. Abbiamo così sostituito due vettori di numeri reali qualsiasi con
due soli numeri interi, `2` e `3`.

Il vantaggio si misura in bit, cioè in risposte a una domanda sì/no. Un
computer scrive di solito un numero reale
qualsiasi con 32 risposte sì/no (il formato a virgola mobile in precisione
singola), quindi un latente di due numeri ne richiedeva 64. Per indicare
invece «il secondo di quattro», cioè un indice in un codebook da quattro voci,
bastano $\log_2 4 = 2$ risposte sì/no.

## Residual vector quantization: strati di precisione

L'esempio mostra già un problema. Sostituire $(0{,}8;\ 0{,}1)$ con $(1;\ 0)$ è
comodo ma grossolano, perché si perde la differenza
$\mathbf{z} - \mathbf{e}_2 = (-0{,}2;\ 0{,}1)$, detta **errore di
quantizzazione** (*quantization error*). In un codec questo errore si ripete su
ogni latente, decine di volte al secondo, e quando è grande fa suonare
metallica una voce. La soluzione più ovvia sarebbe ingrandire il codebook,
aggiungendo prototipi per ridurre la distanza fra ogni latente e il prototipo
più vicino. Questa scelta ha però un costo in bit, e calcolarlo spiega perché
i codec seguono un'altra strada.

Con 3 bit, cioè tre risposte sì/no di seguito, si distinguono
$2 \times 2 \times 2 = 8$ casi; con 10 bit se ne distinguono 1024. Un token,
per indicare un prototipo, deve usare tanti bit quanti bastano a distinguere
tutte le voci dell'elenco, e quindi raddoppiare l'elenco richiede una risposta
in più, non il doppio delle risposte.

Il numero di bit al secondo di cui un codec ha bisogno si chiama **bitrate**, e
si misura in kbps, cioè in migliaia di bit al secondo. Un CD non compresso
richiede circa 1.400 kbps, un MP3 di buona qualità circa 128, e i codec neurali
scendono sotto i 10. Il bitrate va letto nel verso opposto rispetto a quasi
tutti gli altri numeri incontrati finora: più è basso, meglio è, perché a
parità di suono c'è meno da trasmettere.

Partendo dal bitrate si vede perché l'idea di ingrandire il codebook non
funziona. Gli autori di SoundStream, un codec neurale di Google, fanno il
calcolo per il loro caso: 6.000 bit al secondo divisi per 75 latenti al secondo
danno 80 bit per latente, cioè 80 risposte sì/no. Con 80 risposte si
distinguono $2^{80}$ prototipi, e un codebook unico dovrebbe contenerne
altrettanti, un milione di miliardi di miliardi. Il problema è lo spazio
occupato: tutti quei prototipi andrebbero tenuti in memoria e confrontati, uno
per uno, con ogni latente per trovare il più vicino, e nessuna memoria può
contenerli. Otto codebook da 1024 voci, ciascuno dei quali indica una voce con
dieci risposte, usano invece esattamente gli stessi 80 bit, e contengono in
tutto 8.192 prototipi.

La soluzione è la **quantizzazione vettoriale residua** (*residual vector
quantization*, RVQ), una tecnica di codifica del parlato a stadi multipli che
risale agli anni Ottanta {cite}`juang1982multiple`. SoundStream l'ha portata
nei codec neurali {cite}`zeghidour2021soundstream`, ed EnCodec, di Meta, l'ha
adottata {cite}`defossez2023high`. Invece di un solo codebook enorme, [si
mettono in cascata più codebook piccoli, ciascuno dei quali corregge l'errore
lasciato dal precedente]{.pt-matita}.

`````{tab} Elementare

Devi dare un resto di 87 centesimi con le monete. Non cerchi una moneta da 87,
che non esiste: prendi prima la moneta più grande che ci sta, quella da 50, e
restano 37; poi la più grande che ci sta nei 37, quella da 20, e restano 17;
poi una da 10, e restano 7; poi una da 5 e una da 2. Ogni moneta copre ciò che
è avanzato dopo la precedente, e passo dopo passo ti avvicini alla cifra
esatta. Se a un certo passo il resto è già coperto, salti quel passo senza
aggiungere monete: per questo una moneta in più non può allontanarti dalla
cifra.

La RVQ fa la stessa cosa con i vettori del suono. Il primo codebook fornisce
un'approssimazione grossolana, come la moneta da 50. Poi la RVQ calcola di
quanto l'approssimazione sbaglia, cioè il residuo, il resto ancora da coprire,
e chiede a un secondo codebook di approssimare *quel residuo*. Il secondo
codebook lascia a sua volta un residuo più piccolo, che un terzo codebook
approssima ancora, e così via. Alla fine ogni pezzetto di audio diventa una
pila di token, uno per codebook, che insieme lo descrivono con la precisione
necessaria usando pochissimi bit.

Le monete, però, non sono tutte ugualmente utili: le prime coprono quasi tutta
la cifra, le ultime aggiungono pochi centesimi che nessuno nota. Se raddoppi il
numero di monete che usi per ogni resto, occupi il doppio dello spazio nel
borsellino; nel codec vuol dire il doppio dei bit, per una differenza che
l'orecchio non percepisce. Conta anche
quali monete hai in tasca: a parità di numero, un assortimento scelto male ti
lascia molto più lontano dalla cifra.

`````

`````{tab} Superiore

La RVQ applica in cascata $N$ quantizzatori, ciascuno al residuo lasciato dal
precedente. Posto $\mathbf{r}_0 = \mathbf{z}$, al livello $i$ si quantizza il
residuo corrente con il codebook $\mathcal{C}^{(i)}$ e lo si aggiorna:

$$
k_i^\star = \arg\min_{k} \big\lVert \mathbf{r}_{i-1} - \mathbf{e}_k^{(i)} \big\rVert^2,
\qquad
\mathbf{r}_i = \mathbf{r}_{i-1} - \mathbf{e}_{k_i^\star}^{(i)}.
$$

La ricostruzione finale è la somma dei prototipi scelti, $q(\mathbf{z}) =
\sum_{i=1}^{N} \mathbf{e}_{k_i^\star}^{(i)}$, e a quel frame corrisponde la
tupla di $N$ indici $(k_1^\star, \dots, k_N^\star)$, un token per stadio: la
cascata produce quindi $N$ flussi paralleli di interi. Il fatto che ogni stadio
quantizzi il residuo del precedente non basta, da solo, a garantire un
miglioramento. L'errore non può crescere con $N$ se ogni codebook contiene il
vettore nullo, perché scegliere il vettore nullo equivale a non correggere; per
questo motivo il secondo codebook dell'esempio in NumPy lo include. In pratica,
con codebook appresi dai dati, l'errore decresce a ogni stadio.

Il vantaggio rispetto al codebook unico si può quantificare: la cascata
rappresenta $K^N$ combinazioni di prototipi (con $K = 1024$ e $N = 8$ sono
$2^{80}$) eseguendo $N K$ confronti per frame invece di $K^N$. Il limite è che
la ricerca è *greedy*: ogni stadio minimizza l'errore sul residuo che riceve, e
la somma dei prototipi scelti non è in generale la migliore delle $K^N$
combinazioni.

Il bitrate si ricava in modo diretto: con $N$ quantizzatori, codebook di $K$
voci ciascuno e frequenza di frame $f_r$ si ha

$$
\text{bitrate} = N \cdot \log_2 K \cdot f_r,
$$

dove $\log_2 K$ è il numero di bit per indice. EnCodec a $24$ kHz usa codebook
di $K = 1024$ voci ($10$ bit) con $f_r = 75$ frame al secondo: con $N = 8$
quantizzatori si ottengono $8 \cdot 10 \cdot 75 = 6000$ bit/s, cioè 6 kbps.
Variando $N$ si sceglie il compromesso fra bitrate e qualità, da $1{,}5$ kbps
($N=2$) fino a $24$ kbps ($N=32$), con un unico modello. Durante
l'addestramento il numero di stadi si estrae a caso: SoundStream lo estrae per
ogni esempio e chiama questa tecnica *quantizer dropout*, mentre EnCodec
estrae, per ogni batch, uno fra i cinque bitrate previsti, da $1{,}5$ a $24$
kbps. In questo modo i
primi codebook imparano a dare da soli un'approssimazione utilizzabile, e gli
ultimi imparano a rifinirla; durante l'uso, la cascata si tronca al punto
richiesto dal canale
{cite}`zeghidour2021soundstream`.

La formula fornisce il bitrate *nominale*, quello che si ottiene scrivendo ogni
indice sempre con $\log_2 K$ bit. Gli indici, però, non sono equiprobabili, e
un codice a lunghezza variabile può scriverli con un numero medio di bit vicino
alla loro entropia. EnCodec addestra a questo scopo un piccolo Transformer che
predice il token successivo: con il modello a 48 kHz, un flusso da 6 kbps
nominali occupa, dopo questa codifica, $4{,}2$ kbps {cite}`defossez2023high`.
Una voce di codebook che non viene mai scelta è il caso estremo dello stesso
fenomeno: il bitrate nominale le riserva dei bit, ma il simbolo corrispondente
non compare mai.

Il confronto con l’MP3, citato ovunque, riguarda il modello gemello a 48 kHz
stereo: è quel modello a eguagliare un MP3 a 64 kbps, non quello a 24 kHz
monofonico appena descritto, che nell'articolo è confrontato con Opus, EVS e
Lyra-v2. Il gemello arriva ai 6 kbps per un'altra strada: a 48 kHz l'encoder
produce 150 latenti al secondo invece di 75, quindi il
calcolo è $4 \cdot 10 \cdot 150$ invece di $8 \cdot 10 \cdot 75$.

Nelle prove d'ascolto MUSHRA, con voti fino a 100 in cui il valore più alto è
il migliore, il gemello ottiene $82{,}9 \pm 2{,}4$ a 6 kbps, contro
$82{,}7 \pm 3{,}2$ di un MP3 a 64 kbps e lo stesso $82{,}9 \pm 3{,}7$ di Opus a
24 kbps, cioè a quattro volte il suo bitrate. Gli intervalli di confidenza, al
95 %, si sovrappongono in gran parte: la qualità percepita è indistinguibile,
con un decimo dei bit dell'MP3. Il riferimento non compresso ottiene però
$95{,}1 \pm 1{,}8$, e quindi *entrambi*, il codec e l'MP3, si distinguono
dall'originale.

Il bitrate, inoltre, non determina la qualità in modo monotono. Nella stessa
tabella EnCodec ottiene $88{,}0$ a 12 kbps e $87{,}5$ a 24 kbps, due valori
indistinguibili entro l'incertezza dichiarata; e a parità di bit due codec
diversi danno risultati molto lontani (a 6 kbps, $82{,}9$ contro $17{,}7$ di
Opus). Raddoppiare $N$ aspettandosi un guadagno proporzionale è quindi il modo
più comune di sprecare bit, perché il bitrate misura la quantità di dati
trasmessi e non la qualità del suono.

`````

Il risultato della RVQ è una griglia con due dimensioni. Lungo il tempo, il
suono è diviso in brevi intervalli consecutivi, detti **frame**, ciascuno della
durata di una decina di millesimi di secondo. Lungo la profondità, a ogni frame
non corrisponde un solo token ma la pila di token prodotta dalla cascata, uno
per codebook. La {numref}`fig-audio-codec-rvq` mostra la seconda dimensione,
che è quella nuova: un frame solo, l'encoder che lo comprime, la cascata che ne
ricava la pila di token e il decoder che la rilegge.

Con i valori che EnCodec usa per l'audio campionato 24.000 volte al secondo, 75
frame per ogni secondo di audio e 8 token per ogni frame danno 600 simboli al
secondo, al posto di 24.000 campioni. Questa riduzione rende possibile
addestrare un modello di linguaggio sull'audio.

Da quei 600 numeri il decoder produce un suono che *suona* come l'originale, ma
la parola «ricostruire» va presa con cautela. Durante l'addestramento, infatti,
il decoder non impara soltanto a commettere un errore piccolo: accanto a lui
lavora un discriminatore, una seconda rete che ha il solo compito di
distinguere l'audio ricostruito da quello vero. Il discriminatore costringe
così il decoder a produrre un suono che all'ascolto *sembri* vero, e non
soltanto un segnale numericamente vicino all'originale. È il meccanismo delle
{doc}`GAN </GAN/overview>`.

Sotto questa pressione il decoder diventa a tutti gli effetti un piccolo
generatore, guidato dai token che riceve. A bitrate bassi non recupera il
dettaglio più fine (la grana, le code di riverbero, le frequenze più alte), ma
lo reinventa in modo credibile. Gli autori del *Descript Audio Codec* (DAC) lo
misurano sul proprio codec, configurato come EnCodec a 24 kHz
{cite}`kumar2023high`. A
1,5 kbps l'errore campione per campione ha quasi la stessa energia del segnale,
con un rapporto segnale-distorsione (l'SI-SDR) di appena 0,32 dB, mentre un
indice di qualità percepita, il ViSQOL, assegna al suono 4,04 su 5: la fedeltà
sul singolo campione crolla, ma la qualità percepita resta alta.

Per questo motivo, nella sezione {doc}`Generare suono e
musica </Audio/generazione-audio>`, lo stesso decoder potrà fare da generatore
senza cambiare una riga di codice. A quel punto un codec e un modello che
inventa suono differiranno soltanto per la provenienza dei token.

```{figure} ../figures/audio-codec-rvq.svg
:name: fig-audio-codec-rvq
:alt: "Pipeline di un codec neurale: l'onda audio entra in un encoder convoluzionale che la comprime nel latente z; z attraversa il blocco RVQ, tre codebook in cascata dove ognuno quantizza il residuo del precedente ed emette un token intero; i tre flussi di token alimentano un decoder che ricostruisce l'onda."
:width: 100%

Un codec audio neurale. L'encoder comprime l'onda in vettori latenti; la RVQ li
trasforma in una pila di token (uno per codebook, ciascuno sul residuo del
precedente); il decoder ripercorre la strada al contrario e ricostruisce
l'audio.
```

## Un RVQ in miniatura

Tolte le reti neurali, la RVQ è un algoritmo di poche righe: un elenco di
prototipi, la ricerca del più vicino, il calcolo del residuo e un secondo elenco
che lo approssima. Il codice in NumPy lo applica a sei vettori finti di due
numeri ciascuno, estratti a caso, e stampa i due «flussi» di token e,
soprattutto, l'errore, che diminuisce quando si aggiunge il secondo stadio.

Per leggere i numeri senza confondersi servono due avvertenze. La prima: nel
codice i prototipi sono numerati a partire da zero, come si usa in Python,
mentre nella formula partivano da uno, ed è soltanto una diversa convenzione.
La seconda: gli elenchi del codice non sono quelli dell'esempio svolto a mano,
quindi non c'è ragione che i token che ne escono coincidano con il `2` e il
`3` di quell'esempio.

```python
import numpy as np

rng = np.random.default_rng(0)

# Sei pezzetti da due numeri ciascuno: quelli che uscirebbero dall'encoder
Z = rng.uniform(-1, 1, size=(6, 2)).round(2)

# Primo codebook: 4 prototipi grossolani (K = 4)
C1 = np.array([[-0.5, -0.5],
               [ 0.5, -0.5],
               [-0.5,  0.5],
               [ 0.5,  0.5]])

# Secondo codebook: 4 aggiustamenti fini per il residuo (lo zero e' incluso)
C2 = np.array([[ 0.00,  0.00],
               [ 0.30,  0.00],
               [ 0.00,  0.30],
               [-0.30, -0.30]])


def quantizza(V, C):
    """Per ogni riga di V trova il prototipo piu' vicino nell'elenco C."""
    # distanze quadratiche fra ogni pezzetto e ogni prototipo
    d = ((V[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    idx = d.argmin(axis=1)      # posizione del prototipo piu' vicino: il "token"
    return idx, C[idx]          # le posizioni e i pezzetti arrotondati


def mse(A, B):
    """MSE, errore quadratico medio: di quanto sbaglia in media la ricostruzione."""
    return ((A - B) ** 2).mean()


# --- Stadio 1: arrotondo il pezzetto al prototipo piu' vicino ---
idx1, q1 = quantizza(Z, C1)
ric1 = q1                       # ricostruzione con 1 solo stadio

# --- Stadio 2: quantizzo il RESIDUO ---
residuo = Z - q1
idx2, q2 = quantizza(residuo, C2)
ric2 = q1 + q2                  # ricostruzione con 2 stadi

print("vettori da quantizzare:\n", Z)
print("token stadio 1:", idx1.tolist())
print("token stadio 2:", idx2.tolist())
print(f"MSE con 1 quantizzatore: {mse(Z, ric1):.4f}")
print(f"MSE con 2 quantizzatori: {mse(Z, ric2):.4f}")
```

```text
vettori da quantizzare:
 [[ 0.27 -0.46]
 [-0.92 -0.97]
 [ 0.63  0.83]
 [ 0.21  0.46]
 [ 0.09  0.87]
 [ 0.63 -0.99]]
token stadio 1: [1, 0, 3, 3, 3, 1]
token stadio 2: [0, 3, 2, 3, 2, 3]
MSE con 1 quantizzatore: 0.1021
MSE con 2 quantizzatori: 0.0481
```

L'MSE che il codice stampa, cioè l'errore quadratico medio, è la media dei
quadrati delle differenze fra i vettori ricostruiti e quelli veri: più è
piccolo, migliore è la ricostruzione. Con il secondo elenco l'MSE scende da
$0{,}1021$ a $0{,}0481$, cioè a meno della metà, e ogni vettore è ora descritto
da due numeri interi invece che da due numeri reali qualsiasi. È tutta l'idea
della RVQ, in scala di laboratorio: nei codec veri i vettori hanno centinaia di
numeri, gli elenchi migliaia di voci e gli stadi sono otto o più, ma il
meccanismo è esattamente questo.

Nel codice i due elenchi sono scritti a mano; nei codec veri, invece, i
prototipi si imparano insieme all'encoder e al decoder. In SoundStream e in
EnCodec la regola di apprendimento, detta *media mobile*, è semplice: a ogni
batch ogni prototipo viene spostato un poco verso il centro dei vettori che lo
hanno scelto, in modo da rappresentarli meglio. È il meccanismo del k-means,
l'algoritmo di raggruppamento della {doc}`sezione su riduzione e
clustering </MachineLearning/riduzione-clustering>`, applicato un batch alla
volta.

Questa regola porta con sé il difetto caratteristico di tutti i quantizzatori
che la usano. Una voce che nessun vettore sceglie non viene mai spostata, quindi
resta dov'è e continua a non essere scelta: è una voce morta. L'elenco
effettivamente usato si riduce così, senza che nulla lo segnali, a una
frazione di quello dichiarato, mentre il bitrate resta quello calcolato
sull'elenco intero: si trasmettono tutti i bit, ma se ne sfrutta solo una
parte. È il **collasso del codebook** (*codebook collapse*).

La gravità del collasso dipende dall'inizializzazione: se i prototipi partono
dispersi su una regione molto più ampia di quella occupata dai vettori che
dovranno descrivere, ne sopravvivono pochissimi, perché tutti i vettori vengono
assegnati agli stessi due o tre.

I rimedi sono accorgimenti ingegneristici, interni ai codec. Il primo, detto
*restart*, sostituisce le voci mai usate con vettori presi dal batch in
elaborazione in quel momento, e le colloca così in una regione in cui sono
utili; SoundStream lo riprende da Jukebox, ed EnCodec lo adotta a sua volta
{cite}`zeghidour2021soundstream` {cite}`defossez2023high`. DAC
{cite}`kumar2023high` cerca invece il prototipo più vicino in uno
spazio molto più piccolo, di otto dimensioni, mentre i vettori veri ne hanno
1024 (sono i *codici fattorizzati*); inoltre, prima del confronto, porta
prototipi e vettori alla stessa lunghezza.

Nelle prove degli autori di DAC l'efficienza dei codebook, cioè la frazione dei
bit trasmessi che porta informazione, sale dal 97 %, con la sola media mobile,
al 99 %, e il codec comprime l'audio a 44,1 kHz in 8 kbps, circa novanta volte.
Gli stessi autori esaminano poi il *quantizer dropout*, che durante
l'addestramento estrae a caso, per ogni esempio, quanti codebook usare.
Applicato a ogni esempio, peggiora il suono quando si usano tutti i codebook, e
per questo lo applicano a un esempio su due. [Un codebook va sempre misurato
per le voci che usa, non per quelle che dichiara]{.pt-matita}.

Sulla misura della qualità serve poi una distinzione che il gergo del settore
tende a cancellare. L'errore quadratico medio sui campioni non è il criterio
giusto nemmeno per l'addestramento, perché non tiene conto di come l'orecchio
percepisce il suono; i codec veri usano invece perdite calcolate sullo
spettrogramma, insieme al discriminatore, e queste premiano ciò che *suona*
bene. Si tratta però di obiettivi di addestramento: indicano al modello in
quale direzione migliorare, ma non dicono a noi quale qualità abbia raggiunto.
Un discriminatore che giudica buono il generatore con cui è stato addestrato
non fornisce un verdetto indipendente.

Misurare la qualità è un problema diverso, e ancora aperto. Esistono indici che
una macchina calcola automaticamente, e si distinguono per ciò che confrontano.
PESQ, STOI e ViSQOL confrontano due segnali, il suono prodotto dal codec e
l'originale, e per tutti e tre un valore più alto indica una qualità migliore.
PESQ {cite}`rix2001pesq`, nato per il parlato trasmesso su una linea telefonica
a banda stretta, confronta i due suoni frame per frame dopo averli allineati
nel tempo. STOI {cite}`taal2011algorithm` stima quanto il parlato resti
comprensibile, calcolando la correlazione fra gli inviluppi delle due voci su
tratti di qualche centinaio di millisecondi. ViSQOL {cite}`hines2015visqol`
misura quanto si somiglino i due spettrogrammi.

La FAD (*Fréchet Audio Distance*) {cite}`kilgour2019frechet` confronta invece
due *insiemi*: i suoni generati e un insieme di suoni veri. Passa entrambi a
una rete addestrata a classificare l'audio, e ne ottiene due insiemi di
vettori. Approssima ciascuno dei due con una gaussiana, di media
$\boldsymbol{\mu}$ e covarianza $\boldsymbol{\Sigma}$, e misura la distanza di
Fréchet fra le due gaussiane:

$$
\mathrm{FAD} = \lVert \boldsymbol{\mu}_r - \boldsymbol{\mu}_g \rVert^2
+ \mathrm{Tr}\big(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g
- 2\,(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g)^{1/2}\big),
$$

dove l'indice $r$ si riferisce ai suoni veri e $g$ a quelli generati. La FAD è
una distanza, quindi il valore migliore è il più basso; e, confrontando due
insiemi, non dice niente del singolo suono.

Tutti questi indici sono approssimazioni: ciascuno è tarato su un tipo di
difetto, e nessuno è affidabile fuori dal suo ambito. Davanti a un decoder
che reinventa il segnale, PESQ trova differenze in ogni frame anche quando
l'orecchio non ne sente nessuna, e il punteggio crolla per il motivo sbagliato.
Per questo gli articoli del settore continuano a concludersi con prove
d'ascolto svolte da persone, secondo un protocollo che si chiama **MUSHRA**
{cite}`itu2015bs1534`.

Chi ascolta ha da una parte l'originale, dichiarato come tale, che serve da
termine di confronto e non riceve un voto. Dall'altra ha un gruppo di versioni
presentate in ordine casuale, da votare su una scala fino a 100: le versioni da
giudicare, due *ancore* e una seconda copia dell'originale, questa volta
nascosta. La prima ancora è l'originale privato deliberatamente delle
frequenze sopra i 3,5 kHz, la seconda lo stesso originale privato di quelle
sopra i 7 kHz: le due ancore fissano i gradini bassi della scala. La copia
nascosta serve a individuare gli ascoltatori distratti: chi le assegna meno di
90 in più del 15 % delle prove viene escluso.

Per questo, quando un articolo riporta un solo indice automatico, quel valore
va letto come un indizio, non come la misura della qualità.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un codec neurale non segue una lista di regole scritte a mano, come fa
  l'MP3: impara a comprimere per tentativi, come il viaggiatore che a ogni
  viaggio chiude meglio la valigia. Nessuno gli dice che cosa togliere: la
  strozzatura al centro lascia passare poco, e la rete impara a tenere soltanto
  ciò che serve a ricostruire il suono.
- Il passo decisivo è la tavolozza: si tiene un elenco di pezzetti tipici, il
  codebook, e di ogni pezzetto di suono si salva soltanto il *numero di
  posizione* nell'elenco. Quel numero è il token, cioè la lettera dell'alfabeto
  sonoro.
- Una tavolozza sola è troppo grossolana, e per renderla precisa servirebbero
  tantissimi colori. Si fa allora come con il resto in monete: una prima
  tavolozza dà un'approssimazione sommaria, una seconda copre ciò che è
  avanzato, una terza ciò che avanza ancora. Ogni pezzetto di suono diventa
  così una pila di token invece di un token solo.
- Il risultato è che un secondo di musica si scrive con qualche centinaio di
  numeri invece che con decine di migliaia di misure. Il numero di bit
  necessari ogni secondo si chiama bitrate, e qui più è basso, meglio è.
- Due parole vanno prese con cautela, «ricostruire» e «qualità». Il decoder non
  ricostruisce davvero l'originale: a bitrate bassi reinventa in modo credibile
  il dettaglio più fine. E a giudicare la qualità, alla fine, sono ancora
  persone che ascoltano: i numeri calcolati automaticamente sono indizi, non
  verdetti.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un codec neurale non applica regole fisse come l'MP3: è un autoencoder
  (encoder → latente → decoder) che impara a comprimere l'audio, addestrato
  alla ricostruzione.
- La quantizzazione vettoriale {cite}`oord2017neural` rende *discreta* la
  rappresentazione: ogni latente viene sostituito dal prototipo più vicino di
  un codebook, e l'indice del prototipo diventa il token, cioè una lettera
  dell'alfabeto sonoro.
- Un solo codebook è troppo grossolano. La quantizzazione vettoriale residua
  {cite}`zeghidour2021soundstream` {cite}`defossez2023high` dispone più
  codebook in cascata, ciascuno dei quali quantizza il residuo del precedente.
  Rappresenta $K^N$ combinazioni con $NK$ confronti per frame, ma la ricerca è
  greedy.
- L'audio diventa così una griglia di token (tempo × profondità della
  cascata): con EnCodec a 24 kHz, 600 simboli al secondo a 6 kbps. Il bitrate
  vale $N \cdot \log_2 K \cdot f_r$, ma non determina la qualità in modo
  monotono: nelle prove MUSHRA del modello gemello a 48 kHz, 12 e 24 kbps sono
  indistinguibili, e a parità di bit codec diversi distano decine di punti.
- Il decoder non ricostruisce ma risintetizza: addestrato con un
  discriminatore, è un generatore condizionato, e a bitrate bassi inventa il
  dettaglio fine in modo plausibile.
- Due insidie nella misura. La prima è il collasso del codebook: una voce mai
  scelta non viene più aggiornata e muore, quindi il codebook effettivo si
  riduce mentre il bitrate nominale resta invariato (i rimedi sono il
  *restart* delle voci morte e i codici fattorizzati e normalizzati di DAC).
  La seconda è scambiare per metriche le perdite spettrali e i discriminatori,
  che sono obiettivi di addestramento: gli indicatori oggettivi (PESQ, STOI e
  ViSQOL confrontano due segnali e si massimizzano, la FAD confronta due
  insiemi e si minimizza) sono surrogati validi ciascuno nel proprio ambito, e
  il giudizio finale resta affidato a MUSHRA, con riferimento nascosto e
  ancore.
- Nell'esempio in NumPy, con due soli stadi, l'errore di ricostruzione scende
  a meno della metà: è l'intero meccanismo della RVQ in scala di laboratorio.
- Ottenuto l'alfabeto, l'audio *è* una sequenza di simboli, e tutti gli
  strumenti sviluppati per i Transformer diventano applicabili, come mostra la
  sezione sulla generazione.
```

`````

Il codec fornisce quindi due cose. La prima è una griglia di indici, con un
frame ogni 13 millesimi di secondo (75 al secondo, in EnCodec a 24 kHz) e, per
ogni frame, un indice per ciascun codebook della cascata; la seconda è un
decoder capace di trasformare in suono qualunque griglia di questo tipo. Su
quella griglia si può addestrare un modello di linguaggio, ed è il tema di
{doc}`Generare suono e musica </Audio/generazione-audio>`.
