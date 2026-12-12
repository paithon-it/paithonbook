---
titolo_ricerca: "NeRF e splatting: scene che si addestrano"
descrizione: "Come si impara una scena 3D dalle foto: il rendering volumetrico
  differenziabile, la codifica posizionale dei NeRF e lo splatting con le
  gaussiane."
---
# Scene che si addestrano: NeRF e splatting

Nel 1999 le sorelle Wachowski dovevano girare la scena in cui Neo schiva i
proiettili piegandosi all'indietro, mentre la telecamera gli gira attorno. Per
farlo usarono un anello di macchine fotografiche vere, montate su una struttura,
che scattavano una dopo l'altra. Il computer ebbe comunque una parte importante:
ricavava i fotogrammi mancanti fra uno scatto e l'altro a partire da quelli
vicini, e ricostruiva in digitale gli sfondi e i raccordi. Il vincolo decisivo,
però, era fisico: se la telecamera doveva passare per un punto, in quel punto
doveva esserci una macchina fotografica.

L'effetto, detto *bullet time*, richiese quindi una sala di posa e un impianto
costruito appositamente. Era una soluzione di forza bruta a una domanda che la
visione artificiale si pone da sempre: come si ottiene l'immagine di una scena
vista da un punto in cui nessuno si è mai trovato?

Il problema prende il nome di **sintesi di nuove viste** (*novel view
synthesis*), e percorre la strada opposta a quella della {doc}`sezione su
geometria e profondità </VisioneArtificiale/geometria-e-profondita>`: là si
partiva dalle immagini per ricavare la geometria della scena, qui si vuole
tornare alle immagini, viste da posizioni nuove.

Per decenni il problema è stato affrontato in due modi. Il primo consiste nel
ricostruire un modello tridimensionale della scena, cioè una superficie fatta
di triangoli su cui le fotografie vengono applicate come la carta da parati su
un muro, e nel renderizzarlo con la grafica tradizionale: si calcola che
aspetto avrebbe il modello visto da una certa posizione. Questo modo funziona,
ma fallisce dove il mondo non è fatto di superfici nette: capelli, foglie,
fumo, vetro, riflessi. Il secondo rinuncia alla geometria e interpola
direttamente fra le fotografie, come fanno i campi di luce e il rendering
basato su immagini; per riuscirci, però, richiede viste molto fitte
{cite}`szeliski2022computer`.

Nel 2020 un articolo di sei autori di Berkeley, San Diego e Google propose una
strada diversa: invece di ricostruire l'oggetto, addestrare una funzione
$F_\theta$ che associa a ogni punto dello spazio, osservato da una certa
direzione, un colore e una densità {cite}`mildenhall2020nerf`. La funzione non
si scrive a mano: è una rete neurale, un piccolo percettrone multistrato.

Il metodo si chiama **NeRF**, dall'inglese *neural radiance field*, cioè «campo
di radianza neurale». La *radianza* è il nome tecnico della luce che lascia un
punto in una certa direzione, e la parola *campo* indica che questa quantità è
definita in ogni punto dello spazio, come la temperatura dentro una stanza.
L'idea è semplice, e in un paio d'anni ha cambiato il modo in cui si affronta la
sintesi di nuove viste.

## Una scena che risponde a domande

`````{tab} Elementare

Il modello a triangoli della grafica tradizionale, se lo si guarda bene, è un
elenco: questo triangolo sta qui, quest'altro sta là, e sopra ciascuno va
applicata questa immagine. È un archivio, e la sua risoluzione dipende da
quanti triangoli contiene: più sono, più dettagli mostra e più memoria occupa.

Un **campo di radianza**, invece, risponde a una domanda: «in questo punto dello
spazio, visto da questa direzione, di che colore è la materia che si trova lì, e
quanto è solida?». La scena diventa così qualcosa che si può interrogare in ogni
punto e per ogni direzione, e a rispondere è una piccola rete neurale. Il colore
di un pixel si ottiene in un secondo momento, mettendo insieme le risposte di
tutti i punti attraversati dal raggio che arriva a quel pixel.

Questo modo di rappresentare la scena ha due conseguenze, che a prima vista
sembrano strane. La prima è che la scena non ha una griglia: puoi chiedere il
colore in un punto qualsiasi, anche fra due punti che nessuna foto ha osservato
da vicino. L'immagine che ne ricavi ha invece una griglia, quella dei suoi
pixel, ma sei tu a deciderla, con tutti i pixel che vuoi: se ne vuoi il doppio,
fai il doppio delle domande. È la stessa differenza che c'è fra una fotografia,
che ha un numero fisso di pixel, e una formula, a cui puoi chiedere tutti i
valori che vuoi.

Il dettaglio più fine che l'immagine può mostrare, però, non dipende dal numero
delle domande, ma da quanto la rete è riuscita a imparare: oltre quel limite,
più domande producono soltanto più pixel sfocati.

La seconda conseguenza è che la rete non viene addestrata su altre scene, e
quindi non "sa" che cosa siano gli alberi o le sedie. Viene addestrata soltanto
su questa scena, a partire dalle foto che le hai fornito, e [alla fine
dell'addestramento quella rete *è* quella scena]{.pt-matita}: se la scena è una
stanza, la rete è quella stanza scritta sotto forma di pesi, e non un modello
di come sono fatte le stanze in generale.

Il colore dipende anche dalla direzione da cui si guarda. Lo vedi girando
attorno a un tavolo lucido: il riflesso si sposta, e un colore applicato una
volta per tutte su un triangolo non può farlo. La solidità di un punto, invece,
non cambia con la direzione, perché il riflesso si sposta ma il tavolo resta
dov'è. La rete non scopre questa regola da sola: gliela impone il modo in cui è
costruita. Se anche la solidità potesse
cambiare da un punto di vista all'altro, ogni fotografia potrebbe essere
spiegata da una sagoma diversa, valida solo per lei e senza alcun obbligo di
accordarsi con le altre.

`````

`````{tab} Superiore

Un **campo di radianza neurale** è una funzione

$$
F_\theta : (\mathbf{x}, \mathbf{d}) \;\longmapsto\; (\mathbf{c}, \sigma),
\qquad \mathbf{x} \in \mathbb{R}^3, \;\; \mathbf{d} \in \mathbb{S}^2,
$$

realizzata da un percettrone multistrato: la rete riceve in ingresso una
posizione nello spazio e una direzione di vista, e restituisce un colore RGB
$\mathbf{c}$ e una **densità volumetrica** $\sigma \geq 0$. La densità si
interpreta come la probabilità differenziale che un raggio venga fermato in quel
punto.

Il lavoro originale compie due scelte architetturali. La prima è che $\sigma$
dipende soltanto da $\mathbf{x}$, mentre $\mathbf{c}$ dipende da entrambi gli
ingressi. Si tratta di un vincolo imposto a priori, che impedisce alla rete di
inventare una geometria diversa per ogni punto di vista; il vincolo non basta
però a garantire che la geometria appresa sia quella corretta (resta
l'ambiguità fra forma e radianza). La seconda è che la direzione entra
nella rete soltanto all'ultimo strato nascosto, quando la densità è già stata
calcolata a partire dalle sole coordinate: in questo modo la maggior parte della
capacità della rete è dedicata alla struttura della scena e non al suo aspetto.

La rappresentazione è implicita e continua. Poiché non esiste una griglia, la
scala più fine rappresentabile non è fissata da una risoluzione, ma dalla
capacità della rete e dalla frequenza più alta della codifica d'ingresso, quella
posizionale. La memoria occupata coincide con quella dei pesi: nel lavoro
originale 5 MB per scena, contro più di 15 GB per una scena sintetica con LLFF,
il metodo a viste campionate che gli autori usano come termine di confronto.

La funzione $F_\theta$, infine, è ottimizzata per una singola scena. In altri
termini, [è una compressione con perdita di quel particolare insieme di
fotografie, più che un modello che generalizza]{.pt-matita}: una compressione,
però, che si può interrogare da punti di vista nuovi.

`````

## Il rendering volumetrico, e perché è differenziabile

Una funzione che risponde punto per punto non basta: le sue risposte vanno poi
trasformate in un'immagine. Questo passaggio, il rendering volumetrico, è il
cuore del metodo, e non usa una rete ma la fisica del Settecento e
dell'Ottocento, cioè la legge di Beer e Lambert, che descrive come la luce si
attenua attraversando un mezzo torbido.

[Il rendering è differenziabile: autograd attraversa l'intera catena, dal pixel
reso fino ai pesi della rete]{.pt-matita}. Lungo questa catena, infatti, nessun
passaggio produce un salto brusco o prende una decisione netta del tipo «qui mi
fermo», che interromperebbe il gradiente.

```{figure} ../figures/nerf-campo-di-radianza.svg
:name: fig-nerf-rendering
:alt: "Da una fotocamera parte un raggio che attraversa un volume tratteggiato contenente un oggetto. Lungo il raggio sono segnati sette punti di campionamento: quelli nell'aria sono piccoli e vuoti, quelli sulla superficie dell'oggetto sono grandi e pieni. Ogni campione, insieme alla direzione di vista, entra in una piccola rete che restituisce un colore e una densità. I campioni vengono composti in ordine di profondità e producono il colore di un singolo pixel, confrontato con il pixel della fotografia vera."
:width: 96%

Il ciclo con cui si addestra un campo di radianza. Per ogni pixel si lancia un
raggio, si campionano alcuni punti lungo il raggio, si interroga la rete, si
compongono le risposte in ordine di profondità e si confronta il risultato con
la foto vera. Per ogni passaggio si sa calcolare come cambierebbe il risultato
al variare di un numero, e per questo la correzione può ripercorrere la catena
all'indietro.
```

`````{tab} Elementare

Segui {numref}`fig-nerf-rendering`. Dall'obiettivo della fotocamera parte un
filo teso che attraversa la scena, e sul filo si infila qualche decina di
quadratini di carta velina, uno per ogni punto da esaminare. Per ciascun
quadratino si chiede alla rete di che colore è la materia in quel punto e quanto
è solida, e la risposta dà il colore della velina e quanto è fitta. Se guardi il
filo di punta, dalla parte dell'obiettivo, i quadratini si sovrappongono in
un'unica macchia di colore, e quella macchia è un pixel.

I quadratini però non contano tutti allo stesso modo, e per questo si procede
dal primo all'ultimo, tenendo il conto di quanta luce lasciano passare le veline
già incontrate. Una velina quasi trasparente, ad esempio, conta poco anche se
sta davanti a tutte; una velina fitta conta per intero se è la prima, e quasi
niente se davanti ne ha un'altra fitta che la nasconde. La seconda velina conta
in proporzione alla luce che attraversa la prima, la terza in proporzione a
quella che attraversa le prime due, e così via fino in fondo al filo.

Lungo il filo nessuno dice mai «qui comincia una superficie, mi fermo». Nessun
quadratino viene scelto e nessuno viene scartato: si fanno soltanto
moltiplicazioni e somme, e di una catena di moltiplicazioni e somme si sa sempre
dire come cambierebbe il risultato se uno dei numeri fosse leggermente più
grande.

La macchia si mette accanto al pixel vero della fotografia, e si misura di
quanto differisce. Proprio perché si sa come cambierebbe il risultato, si può
poi tornare indietro lungo il filo per vedere quali veline avrebbero dovuto
essere più chiare o più rade, e correggere la rete di conseguenza.
L'operazione si ripete da capo per milioni di pixel presi a caso da tutte le
foto. Nessuno ha mai indicato alla rete dove sono le superfici: emergono da
sole.

Resta da decidere a quali distanze infilare i quadratini. Se le distanze fossero
sempre le stesse, la rete verrebbe interrogata sempre negli stessi punti:
imparerebbe bene quelli e male ciò che sta in mezzo, e la scena apparirebbe a
scalini. Il filo, allora, si divide in tratti uguali, e in ogni tratto il
quadratino si mette in un punto scelto a caso.

Quasi tutti i quadratini, inoltre, finiscono nell'aria vuota, dove non c'è
niente da vedere. Per non sprecarli si fa prima una passata rada, che serve a
capire dove si trova qualcosa, e poi una seconda passata che aggiunge
quadratini soltanto lì. Anche la passata rada viene confrontata con le foto e
corretta: altrimenti non imparerebbe mai a indicare dove conviene aggiungerli.

Con una fotografia sola, la rete potrebbe riprodurla alla perfezione mettendo un
muro dipinto subito davanti all'obiettivo: da quel punto il muro appare identico
alla foto, ma della scena non dice niente. Dal punto in cui è stata scattata una
seconda fotografia, però, quel muro si vede di taglio, e non somiglia a niente
di ciò che quella foto mostra. Ogni fotografia in più esclude quindi
moltissime soluzioni di comodo. Con qualche decina di fotografie scattate
tutt'attorno, le sagome che le spiegano tutte insieme, senza contraddirne
nemmeno una, sono sostanzialmente quelle vere.

Non sono però le uniche: anche una sagoma sbagliata può accordarsi con tutte le
foto, se la si dipinge con colori che cambiano molto rapidamente a seconda del
punto da cui la si guarda. Di solito la rete evita questa trappola, perché
colori di questo tipo le riescono male, e tende verso la spiegazione più
semplice. La garanzia, comunque, non c'è, e nelle zone osservate da una sola
fotografia, o da nessuna, la rete inventa.

`````

`````{tab} Superiore

Consideriamo un raggio $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, limitato fra
$t_n$ e $t_f$. Il suo colore è dato dall'integrale del **rendering
volumetrico**:

$$
C(\mathbf{r}) = \int_{t_n}^{t_f} T(t)\, \sigma(\mathbf{r}(t))\,
\mathbf{c}(\mathbf{r}(t), \mathbf{d})\; \mathrm{d}t,
\qquad
T(t) = \exp\!\left(-\int_{t_n}^{t} \sigma(\mathbf{r}(s))\,\mathrm{d}s\right).
$$

Il termine $T(t)$ è la **trasmittanza** (*transmittance*), cioè la frazione di
luce che arriva fino a $t$ senza essere stata assorbita. Questa espressione è la
legge di Beer-Lambert: un punto contribuisce al colore in proporzione a quanto è
denso *e* a quanto è libero il tratto di raggio che lo precede.

In pratica l'integrale si valuta per quadratura su $N$ campioni con passo
$\delta_i = t_{i+1} - t_i$, supponendo $\sigma$ e $\mathbf{c}$ costanti dentro
ciascun intervallo. Sotto questa ipotesi la quadratura è esatta, e l'unica
approssimazione è quella del campionamento: dove i campioni sono radi, una
superficie più sottile di $\delta_i$ può sparire del tutto. Il colore stimato è
quindi

$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i\,\alpha_i\, \mathbf{c}_i,
\qquad
\alpha_i = 1 - e^{-\sigma_i \delta_i},
\qquad
T_i = \prod_{j<i} (1 - \alpha_j).
$$

La forma discreta è l’*alpha compositing* classico della grafica, cioè
l'operatore "sopra" di Porter e Duff, in cui l'opacità è ricavata dalla densità.
I pesi $w_i = T_i \alpha_i$ formano una distribuzione lungo il raggio: la loro
massa $\sum_i w_i$ è l'opacità totale, e la somma $\sum_i w_i t_i$, divisa per
questa massa, è la profondità attesa. Di conseguenza si ottiene una mappa di
profondità senza calcoli aggiuntivi e senza una supervisione dedicata.

La divisione per la massa è necessaria: la somma pesata delle profondità non è
ancora una media, perché i $w_i$ sommano a uno solo se il raggio è
completamente opaco. Dove non lo è, se non si divide per $\sum_i w_i$, la
profondità risulta sistematicamente più corta del vero.

Con una sola rete la loss è la più semplice possibile, cioè l'errore
quadratico fra i pixel resi e quelli osservati, sommato sui raggi di un batch:

$$
\mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}}
\big\| \hat{C}(\mathbf{r}) - C_{\text{vera}}(\mathbf{r}) \big\|_2^2 .
$$

Ogni operazione della catena (interrogazione della rete, esponenziali, prodotti
cumulati, somma pesata) è derivabile, quindi il gradiente $\nabla_\theta
\mathcal{L}$ si ottiene per differenziazione automatica, come per qualunque
altra rete. Grazie al rendering differenziabile la supervisione proviene
soltanto dalle immagini, e la struttura tridimensionale emerge come la
spiegazione più semplice fra quelle coerenti con tutte le immagini insieme.

Questa spiegazione non è però l'unica possibile. Anche una geometria sbagliata
riproduce le viste di addestramento, se per ogni punto della superficie il
colore emesso in ciascuna direzione è scelto ad arte: è
l’**ambiguità fra forma e radianza** (*shape-radiance ambiguity*)
{cite}`zhang2020nerfpp`. Secondo l'ipotesi degli autori di quell'analisi, NeRF
di solito la evita per due ragioni. In primo luogo, quel colore dovrebbe variare
molto rapidamente con la direzione, e un MLP di capacità limitata rappresenta
male funzioni di questo tipo; in secondo luogo, la direzione entra nella rete
soltanto vicino all'uscita, e questo favorisce colori che cambiano dolcemente.
Non esiste tuttavia alcuna garanzia.

Il lavoro originale adotta anche due accorgimenti pratici. Il primo riguarda la
posizione dei campioni, che non è fissa: altrimenti la rete verrebbe valutata
sempre negli stessi punti e la rappresentazione si discretizzerebbe. Si divide
quindi $[t_n, t_f]$ in $N$ intervalli uguali, e in ciascuno si estrae un
campione a caso,

$$
t_i \sim \mathcal{U}\Big[\,t_n + \tfrac{i-1}{N}(t_f - t_n),\;
t_n + \tfrac{i}{N}(t_f - t_n)\Big].
$$

Il secondo è il **campionamento in due fasi** (*hierarchical sampling*), pensato
per non sprecare calcolo nello spazio vuoto. Una rete grossolana valuta
$N_c = 64$ campioni e ne ricava i pesi $w_i$. Normalizzati come
$\hat{w}_i = w_i/\sum_j w_j$, questi pesi definiscono lungo il raggio una
densità di probabilità costante a tratti, da cui si estraggono per trasformata
inversa altri $N_f = 128$ campioni, concentrati dove i pesi sono grandi. Una
rete fine valuta infine tutti gli $N_c + N_f$ campioni e rende il colore finale.
Poiché le reti sono due, la loss ha due termini,

$$
\mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}}
\big\| \hat{C}_c(\mathbf{r}) - C_{\text{vera}}(\mathbf{r}) \big\|_2^2
+ \big\| \hat{C}_f(\mathbf{r}) - C_{\text{vera}}(\mathbf{r}) \big\|_2^2 ,
$$

dove $\hat{C}_c$ e $\hat{C}_f$ sono i colori resi rispettivamente dalla rete
grossolana e da quella fine. La rete grossolana impara soltanto dal proprio
termine, perché il gradiente non attraversa il campionamento. In tutto, per
ogni raggio si eseguono $64 + 192 = 256$ valutazioni di rete, e per un'immagine
$800 \times 800$, cioè per $640\,000$ raggi, circa $1{,}6 \cdot 10^8$: è questo
il costo che i metodi successivi hanno fatto crollare.

`````

## Perché serve la codifica posizionale

C'è un dettaglio del metodo, la codifica posizionale, senza il quale tutto si
riduce a un'immagine sfocata. La ragione è che [le reti fanno una gran fatica a
imparare tutto ciò che cambia in fretta da un punto all'altro]{.pt-matita}. Lo
stesso limite si incontrerà nel {doc}`capitolo sulle PINN
</PINN/applicazioni-limiti>` (le reti a cui si insegna una legge fisica), con le
soluzioni che passano da un valore all'altro in uno spazio brevissimo, i
cosiddetti *fronti ripidi*. Qui il limite compare per la prima volta, insieme
alla sua soluzione.

`````{tab} Elementare

Una rete che riceve direttamente le coordinate $(x, y, z)$ impara subito un
muro uniforme, che nello spazio cambia lentamente, ma quasi mai il bordo netto
fra il muro e la finestra o la trama del legno, che cambiano in fretta. Il
risultato è una scena corretta nell'insieme, ma avvolta nella nebbia.

Per questo alla rete non si danno le coordinate, ma molte onde calcolate a
partire da esse. Sono onde regolari, che in matematica si chiamano seno e
coseno: la coordinata entra in un'onda e ne esce un numero fra $-1$ e $1$, che
dice in quale punto dell'onda si trova. Le onde usate sono una decina, e
ciascuna è fitta il doppio della precedente.

Il vantaggio si vede con due numeri. I punti $0{,}30$ e $0{,}31$ sono quasi
identici, e per la rete distinguerli è molto difficile. Dopo l'onda più lenta
restano quasi identici, come ci si aspetta. Dopo la decima onda, che è
cinquecento volte più fitta, uno dei due cade nel cavo dell'onda e l'altro dalla
parte opposta, ben sopra lo zero, e i due valori diventano lontanissimi. In
questo modo la rete non deve più cogliere differenze minime: le basta guardare
l'onda giusta.

Questo procedimento si chiama **codifica posizionale**, e la stessa formula, con
lo stesso nome, tornerà nel {doc}`capitolo sui Transformer
</Transformers/architettura>`, ma per risolvere un altro problema. Là una rete
che non ha alcun senso dell'ordine deve sapere in quale posto della frase si
trova ogni parola; qui le onde servono a far arrivare alla rete le variazioni
rapide di una coordinata che cambia con continuità.

`````

`````{tab} Superiore

Il fenomeno si chiama **spectral bias**: una rete densa apprende le componenti
di Fourier a bassa frequenza in poche iterazioni, e quelle ad alta frequenza in
un numero di iterazioni molto maggiore {cite}`rahaman2019spectral`. Per un campo
di radianza si tratta di un ostacolo serio, perché il dettaglio visivo *è* alta
frequenza.

La soluzione adottata è la **codifica posizionale**, che mappa l'ingresso in uno
spazio di dimensione maggiore prima di passarlo alla rete:

$$
\gamma(p) = \big(\sin(2^0 \pi p),\, \cos(2^0 \pi p),\, \dots,\,
\sin(2^{L-1} \pi p),\, \cos(2^{L-1} \pi p)\big),
$$

applicata separatamente a ciascuna delle tre coordinate (con $L = 10$ nel lavoro
originale) e alle componenti della direzione (con $L = 4$).

Questa scelta ha una giustificazione teorica, che si formula nel regime del
**neural tangent kernel**. In questo regime una rete larga, addestrata con passi
piccoli, si comporta come una regressione con un nucleo fisso, nel senso del
{doc}`kernel trick </MachineLearning/svm-kernel>`: il nucleo è il prodotto
scalare fra i gradienti della rete calcolati nei due punti, e non va confuso con
la media pesata di Nadaraya-Watson. Lungo ogni autovettore del nucleo l'errore
diminuisce con una velocità proporzionale al relativo autovalore. Per un MLP
con ingresso a bassa dimensione gli autovalori decrescono rapidamente al
crescere della frequenza, e di conseguenza le alte frequenze richiedono un
numero di passi impraticabile. Tancik e colleghi mostrano che le *Fourier
features* rendono il nucleo stazionario, con una banda che si regola scegliendo
le frequenze {cite}`tancik2020fourier`.

La codifica presuppone coordinate normalizzate, che in NeRF stanno dentro
$[-1, 1]$. Con questa normalizzazione la frequenza più alta, $2^{L-1}\pi$, fissa
la scala più fine rappresentabile, e un valore di $L$ troppo grande produce
rumore ad alta frequenza invece che dettaglio.

La forma coincide con quella della codifica posizionale dei Transformer, cioè
sinusoidi a frequenze in progressione geometrica, ma lo scopo è diverso, come
precisano gli stessi autori di NeRF nel punto in cui la introducono. Nei
Transformer la codifica fornisce le posizioni discrete dei token a
un'architettura che non ha alcuna nozione di ordine; in NeRF mappa coordinate
continue in uno spazio di dimensione maggiore, affinché l'MLP approssimi più
facilmente una funzione ad alta frequenza {cite}`mildenhall2020nerf`. Cambiano
inoltre il dominio, fatto di posizioni intere in una sequenza nel primo caso e
di coordinate reali in $\mathbb{R}^3$ nel secondo, e la scelta delle frequenze,
che in NeRF dipende dalla risoluzione più fine che si vuole rappresentare.

`````

## Il costo, e come è crollato

Il NeRF originale dava risultati splendidi, ma richiedeva tempi proibitivi:
uno o due giorni di addestramento su una GPU per una sola scena, e decine di
secondi per rendere un fotogramma. Con tempi simili il metodo restava un
risultato di ricerca, inutilizzabile nella pratica. In due anni, però,
l'addestramento è sceso a pochi minuti e il rendering di un fotogramma a
qualche decina di millisecondi; con lo splatting, nel 2023, si è arrivati al
tempo reale.

`````{tab} Elementare

Per ogni pixel, fra la passata rada e quella fitta, servono un paio di centinaia
di interrogazioni della rete, e un'immagine ha centinaia di migliaia di pixel:
se la rete è grande, il lavoro richiede un tempo enorme. L'idea che ha cambiato
la situazione è stata smettere di chiedere alla rete di ricordare anche dove si
trovano le cose, e darle un aiuto esterno.

Sulla scena si appoggia una griglia, e a ogni nodo della griglia corrisponde un
foglietto su cui sono scritti alcuni numeri. Quando si chiede il colore di un
punto, si leggono i foglietti dei nodi vicini, si mescolano i loro numeri dando
più peso ai nodi più vicini, e il risultato si passa alla rete. [La rete deve
solo interpretare quei numeri, non memorizzare la scena, e quindi può essere
piccolissima]{.pt-matita}.

All'inizio i numeri sui foglietti sono casuali, e si imparano come tutto il
resto: si rende un pixel, si misura quanto è sbagliato e si porta la correzione
all'indietro fino ai foglietti, ritoccandoli di poco. Le griglie, poi, non sono
una sola ma una quindicina, dalla più rada alla più fitta: in questo modo una
griglia può registrare dov'è il tavolo e un'altra dove sono le venature del
legno.

I foglietti però sono in numero limitato, molto inferiore a quello dei nodi
delle griglie più fitte. Ogni nodo trova il suo foglietto con una regola
fissa, che a partire dalle coordinate del nodo calcola il numero di un
foglietto, e può capitare che due nodi lontanissimi fra loro finiscano sullo
stesso foglietto.

Nessuno interviene per separare questi nodi, eppure il metodo funziona lo
stesso, per due ragioni. La prima è che, di due nodi che condividono un
foglietto, quasi sempre uno sta nell'aria vuota, dove nessun pixel sbagliato
richiede correzioni: sul foglietto finisce quindi scritto ciò che serve
all'altro nodo, quello in cui c'è materia. La seconda è che le griglie sono
molte, ciascuna con i nodi a una distanza diversa: due punti della scena che su
una griglia si contendono un foglietto, sulle altre finiscono quasi sempre su
foglietti diversi.

Quando invece il foglietto è condiviso da due nodi che stanno entrambi su una
superficie, quella griglia non può soddisfarli tutti e due, e a recuperare il
dettaglio devono essere le altre griglie.

Altri metodi hanno eliminato del tutto la rete, scrivendo sui foglietti
direttamente il colore e la solidità. Anche questa soluzione funziona, ma i
foglietti diventano così numerosi da occupare gigabyte di memoria.

I foglietti sono un esempio del compromesso fra memoria e calcolo che si
incontra ovunque nell'informatica, come quando si tengono le tabelline scritte
su un foglio invece di rifare la moltiplicazione ogni volta. In questo caso la
memoria è abbondante, mentre il calcolo era la risorsa scarsa, e spostare il
carico dal calcolo alla memoria ha accorciato l'addestramento di diversi ordini
di grandezza.

`````

`````{tab} Superiore

**Instant-NGP** usa una rete minuscola e sostituisce la codifica sinusoidale con
una **codifica hash multirisoluzione** (*multiresolution hash encoding*), cioè
una sequenza di livelli di griglia a risoluzioni crescenti in progressione
geometrica. Ogni livello ha una tabella di vettori di feature addestrabili,
indicizzata da una funzione hash spaziale. Per codificare un punto si
interpolano trilinearmente, in ogni livello, i vettori degli otto vertici della
cella che lo contiene; i risultati dei livelli si concatenano e si passano a due
MLP minuscoli, uno per la densità, con un solo strato nascosto da 64 unità, e
uno per il colore, con due strati nascosti {cite}`muller2022instant`.

L'aspetto controintuitivo è che le collisioni nella tabella hash, cioè i punti
diversi che finiscono sulla stessa voce, non vengono risolte ma lasciate come
sono. Il gradiente medio di due punti che collidono è dominato da quello del
punto in cui c'è densità, perché la regione vuota contribuisce poco alla loss.
Inoltre i livelli a risoluzione diversa collidono in modi diversi, e l'ambiguità
di un livello viene quindi sciolta dagli altri. Il risultato è un addestramento
più veloce di ordini di grandezza, con qualità paragonabile, e il rendering di
un fotogramma in alta definizione in qualche decina di millisecondi.

Negli stessi mesi altri metodi eliminavano del tutto la rete. Plenoxels
{cite}`fridovichkeil2022plenoxels`, ad esempio, ottimizza direttamente una
griglia sparsa di coefficienti (la densità e le armoniche sferiche per il
colore) e sui banchi di prova abituali raggiunge la qualità di NeRF cento volte
più in fretta, ma occupa gigabyte di memoria per scena. La codifica hash
ottiene velocità simili con una memoria da circa quaranta a duecento volte più
piccola: nella tabella di confronto di Kerbl e colleghi, Plenoxels occupa fra
2,1 e 2,7 GB per scena, Instant-NGP fra 13 e 48 MB {cite}`kerbl20233d`.

In sintesi, [una parte sostanziale della rappresentazione si è spostata dai
pesi a una struttura dati esplicita e addestrabile]{.pt-matita}. Il campo resta
continuo, ma non è più contenuto interamente nell'MLP.

`````

## Splatting: dai raggi alle gaussiane

Nel 2023 lo stesso obiettivo è stato raggiunto per un'altra strada: invece di
cambiare il modo di ottimizzare la rappresentazione, si è cambiata la
rappresentazione stessa, che è diventata un insieme di gaussiane
tridimensionali.

`````{tab} Elementare

Il rendering per raggi ha un costo intrinseco: lungo ogni raggio bisogna
*cercare* dove si trova la materia, e la maggior parte dei campioni cade nel
vuoto. Che cosa succede se, invece di cercare la materia partendo dall'occhio,
si parte dalla materia e la si proietta sullo schermo?

È l'idea dello **splatting**, dall'inglese *splat*, il rumore di qualcosa di
morbido che si spiaccica. La scena viene rappresentata come qualche milione di
granelli sfumati, ciascuno con la sua posizione, la sua forma (schiacciata,
allungata, orientata come serve), il suo colore, che come prima cambia a seconda
del punto da cui guardi, e la sua trasparenza.

Per produrre un'immagine si spiaccica ogni granello sullo schermo, si ordinano i
granelli dal più vicino al più lontano e si sovrappongono in quest'ordine.
L'ordine conta perché un granello davanti nasconde in parte quello dietro, e la
sovrapposizione è la stessa somma pesata delle veline sul filo: il primo
granello conta per intero, quelli successivi per la luce che resta. [Non c'è
nessuna ricerca, nessun campionamento a vuoto, e le schede grafiche fanno
questo tipo di lavoro da trent'anni]{.pt-matita}.

C'è però un'approssimazione, e riguarda la proiezione. Un granello
ovale resta un ovale regolare finché lo si guarda più o meno di fronte; verso i
bordi dell'inquadratura la prospettiva lo deforma, ma il rendering continua a
trattarlo come un ovale. Al centro dell'immagine la differenza non si nota, agli
angoli sì, ed è lì che conviene cercare i difetti.

Il risultato è una scena che si può guardare in tempo reale, muovendosi
liberamente, con la stessa qualità di prima. L'addestramento segue lo stesso
schema: si confronta l'immagine con le foto e si corregge. In questo caso,
però, a essere corretti sono la posizione, la forma, il colore e la
trasparenza dei granelli, e non i pesi di una rete; di tanto in tanto, poi, si
aggiungono granelli dove manca dettaglio e si tolgono quelli inutili.

Lo svantaggio è la memoria: milioni di granelli, ciascuno descritto da una
sessantina di numeri, occupano centinaia di megabyte, mentre la rete di NeRF ne
occupava pochi. Inoltre, nelle zone che le foto hanno inquadrato poco, i
granelli si dispongono male: compaiono macchie allungate, e qualche granello
grosso appare e scompare di colpo mentre ci si muove.

`````

`````{tab} Superiore

Il **3D Gaussian Splatting** rappresenta la scena con un insieme di gaussiane
tridimensionali anisotrope. Ciascuna è definita da un centro
$\boldsymbol{\mu}$, da una covarianza $\boldsymbol{\Sigma}$, da un'opacità e dai
coefficienti di armoniche sferiche che descrivono il colore in funzione della
direzione {cite}`kerbl20233d`. La covarianza è parametrizzata come
$\mathbf{R} \mathbf{S} \mathbf{S}^\top \mathbf{R}^\top$, con scala e rotazione
separate, per mantenerla semidefinita positiva durante l'ottimizzazione.

La proiezione di una gaussiana 3D sul piano immagine è ancora, con buona
approssimazione, una gaussiana 2D, e [questo fa del rendering una
rasterizzazione invece di un *ray marching*]{.pt-matita}: le gaussiane si
ordinano per profondità e si compongono con la stessa somma
$\hat{C} = \sum_i \mathbf{c}_i\, \alpha_i \prod_{j<i} (1 - \alpha_j)$. In questo
caso, però, l'opacità non deriva da una densità integrata lungo il raggio, ma
dalla gaussiana proiettata, valutata nel
pixel $\mathbf{u}$, $\alpha_i = o_i \exp\!\big(-\tfrac{1}{2}(\mathbf{u} -
\boldsymbol{\mu}'_i)^\top \boldsymbol{\Sigma}'^{-1}_i (\mathbf{u} -
\boldsymbol{\mu}'_i)\big)$, con $o_i$ l'opacità appresa e
$\boldsymbol{\mu}'_i$, $\boldsymbol{\Sigma}'_i$ centro e covarianza proiettati.

L'ordinamento si esegue una volta per ogni tile di $16 \times 16$ pixel, in base
ai centri delle gaussiane, e non pixel per pixel: per questo, dove due gaussiane
si compenetrano, l'ordine può cambiare bruscamente da un fotogramma all'altro.
D'altra parte, suddiviso per tile, il lavoro si distribuisce bene sui blocchi di
calcolo di una scheda grafica.

Con la proiezione prospettica esatta, che divide per $Z$, l'immagine di una
gaussiana non è una gaussiana. Lo diventa se la proiezione viene linearizzata
localmente, e in tal caso la covarianza proiettata è $\boldsymbol{\Sigma}' =
\mathbf{J}\mathbf{W}\boldsymbol{\Sigma}\mathbf{W}^\top \mathbf{J}^\top$, dove
$\mathbf{W}$ è la trasformazione di vista e $\mathbf{J}$ lo jacobiano
dell'approssimazione affine della proiezione; è il procedimento dello
*splatting* con filtro ellittico della grafica volumetrica. L'errore di questa
approssimazione si vede ai bordi dell'inquadratura, dove la linearizzazione è
meno accurata.

Nelle scene reali le gaussiane non sono inizializzate a caso, ma sui punti della
nuvola che la *structure from motion* produce insieme alle pose. Gli autori
ottengono la sintesi di nuove viste in tempo reale ($\geq$ 30 fotogrammi al
secondo) a risoluzione 1080p, con una qualità pari a quella dei migliori campi
di radianza pubblicati fino ad allora e con tempi di addestramento competitivi.

Qui come in tutta la sintesi di viste, la qualità si misura su fotografie
escluse dall'addestramento: si rendono le immagini dalle pose di quelle
fotografie e le si confronta con gli originali. Le misure usate sono tre. Il
PSNR, $10\log_{10}(\mathrm{MAX}^2/\mathrm{MSE})$ in decibel, esprime l'errore
quadratico in scala logaritmica, e un valore più alto indica una qualità
migliore. L'SSIM confronta luminanza, contrasto e struttura su finestre locali;
anche qui un valore più alto è migliore, fino a un massimo di $1$
{cite}`wang2004image`. LPIPS, infine, è la distanza fra le attivazioni di una
rete addestrata: un valore più basso è migliore, e questa misura segue meglio
delle altre due il giudizio umano sulle sfocature
{cite}`zhang2018unreasonable`.

Anche la loss è diversa da quella di NeRF: combina l'errore assoluto sui pixel
con un termine strutturale, $\mathcal{L} = (1-\lambda)\,\mathcal{L}_1 +
\lambda\,\mathcal{L}_{\text{D-SSIM}}$, con $\lambda = 0{,}2$.

L'ottimizzazione alterna la discesa del gradiente sui parametri a un **controllo
adattivo della densità**. Le gaussiane con un gradiente di posizione grande
vengono clonate, se sono piccole, o divise, se sono grandi. Nel primo caso la
scena è sotto-ricostruita, cioè manca geometria e occorre coprirla; nel secondo
è sovra-ricostruita, cioè una sola gaussiana copre un'area ampia che contiene
dettagli da rappresentare. Le gaussiane quasi trasparenti, infine, vengono
rimosse. Si ottiene così una rappresentazione esplicita che si comporta come se
fosse continua, e che segna un ritorno alle primitive geometriche, questa volta
con la loss differenziabile del rendering neurale.

Questa velocità richiede però molta memoria. Ogni gaussiana è descritta da 59
numeri: 3 per il centro, 3 per la scala, 4 per la rotazione scritta come
quaternione, 1 per l'opacità e 48 coefficienti di armoniche sferiche, quattro
bande per tre canali. In virgola mobile a 32 bit sono 236 byte, e una scena
contiene milioni di gaussiane. Nei dati del lavoro originale, di conseguenza, la
memoria occupata va da 411 a 734 MB, contro gli 8,6 MB di Mip-NeRF 360 e i
13-48 MB di Instant-NGP.

Gli autori elencano anche i limiti del metodo: artefatti nelle zone osservate
male, gaussiane allungate o a macchie, e salti improvvisi (*popping*) quando
l'ottimizzazione crea gaussiane grandi o quando l'ordinamento cambia da un
fotogramma all'altro. L'assenza di qualunque regolarizzazione aggrava questi
difetti {cite}`kerbl20233d`.

`````

## Cosa questo cambia, e cosa resta difficile

Per usare questi metodi servono da qualche decina a un centinaio di fotografie
di una scena ferma, quante se ne scattano in un paio di minuti girandoci attorno
con il telefono, e bisogna sapere da dove ciascuna è stata scattata. Con alcuni
minuti di calcolo per le griglie hash, o qualche decina di minuti per lo
splatting alla qualità più alta, dalle fotografie si ricava una rappresentazione
che si può guardare da punti di vista nuovi, comprese le trasparenze e i
riflessi; con lo splatting, la si guarda in tempo reale.

Le pose delle fotocamere si ricavano con la *structure from motion* della
{doc}`sezione su geometria e profondità <geometria-e-profondita>`, e quando sono
sbagliate la ricostruzione esce confusa, come spiega quella sezione. In questo
modo la geometria classica è diventata l'infrastruttura su cui questi metodi
poggiano.

Alcune questioni restano aperte, del tutto o in parte:

- Nei metodi originali si addestra una scena alla volta, e un modello addestrato
  su una scena non aiuta a ricostruirne un'altra. Esistono modelli addestrati
  su moltissime scene che ne ricostruiscono una nuova in un solo passaggio,
  anche da una o poche viste {cite}`yu2021pixelnerf`, e altri che ricavano la
  geometria di una coppia di fotografie senza conoscerne le pose
  {cite}`wang2024dust3r`. Quando le viste sono fitte, però, la loro qualità è
  inferiore a quella dell'ottimizzazione su una scena sola.
- Le scene sono statiche. Estendere questi metodi al tempo, con persone che si
  muovono o foglie che oscillano, è possibile ed è oggetto di ricerca attiva, ma
  aggiunge una dimensione a un problema che già ammette più soluzioni (un
  problema *mal posto*, nel linguaggio tecnico).
- Modificare la scena è difficile. Una **mesh**, cioè un elenco di triangoli, si
  modifica facilmente: basta spostare un vertice o cambiare una texture. Un
  campo di radianza, invece, è una funzione appresa, e per una funzione
  un'istruzione come "sposta quella sedia" non ha un significato ovvio. Lo
  splatting, che è una rappresentazione esplicita, si presta un po’ meglio alle
  modifiche, e anche per questo ha avuto successo.

Questi metodi, infine, non capiscono la scena: non sanno che c'è una sedia, non
sanno che il tavolo continua dietro il vaso, e non sanno che cosa succederebbe
se lo si spingesse. [Sono, in definitiva, un'interpolazione straordinariamente
buona fra le fotografie che hanno visto]{.pt-matita}. La differenza fra saper
rigenerare le apparenze di un mondo e averne un modello è il tema del
{doc}`capitolo sui world model </WorldModels/overview>`, e questi sistemi stanno
tutti dalla parte delle apparenze.

## In pratica: la composizione lungo un raggio

Il cuore del metodo, la somma pesata lungo il raggio, si scrive in cinque righe
di NumPy e si può esaminare da vicino senza addestrare niente. Costruiamo un
raggio che attraversa sei metri di vuoto con una superficie opaca a quattro
metri, e vediamo quanto conta ciascun punto. Nel codice si chiamano pesi i
numeri che dicono quanto ogni punto del raggio contribuisce al colore finale:
non hanno niente a che vedere con i pesi di una rete.

```python
import numpy as np

def rendi_raggio(sigma, colori, delta):
    """Composizione volumetrica lungo un raggio.
    sigma: densità per campione; colori: (N,3); delta: passo fra i campioni."""
    alpha = 1.0 - np.exp(-sigma * delta)                 # quanto ogni campione occlude
    trasmittanza = np.cumprod(np.concatenate([[1.0], 1.0 - alpha[:-1]]))
    pesi = trasmittanza * alpha                          # quanto ogni campione conta
    return (pesi[:, None] * colori).sum(axis=0), pesi

N, lunghezza = 60, 6.0
delta = lunghezza / N                                    # 10 cm fra un campione e l'altro
t = np.arange(N) * delta                                 # 0.0, 0.1, ... 5.9 metri

# vuoto, e a quattro metri una superficie opaca
sigma = np.where(np.isclose(t, 4.0), 60.0, 0.0)
colori = np.tile(np.array([0.71, 0.33, 0.17]), (N, 1))   # terracotta

C, pesi = rendi_raggio(sigma, colori, delta)
print("colore reso       :", [round(float(c), 3) for c in C])
print("massa dei pesi    :", round(float(pesi.sum()), 4))
print("profondità attesa :", round(float((pesi * t).sum()), 3), "m")

# la stessa scena riempita di nebbia: nessuna superficie, i pesi si spalmano
C2, pesi2 = rendi_raggio(np.full(N, 0.45), colori, delta)
print("massa con la nebbia:", round(float(pesi2.sum()), 4))
print("picco dei pesi    :", round(float(pesi2.max()), 4),
      "contro", round(float(pesi.max()), 4), "della superficie")
```

```text
colore reso       : [0.708, 0.329, 0.17]
massa dei pesi    : 0.9975
profondità attesa : 3.99 m
massa con la nebbia: 0.9328
picco dei pesi    : 0.044 contro 0.9975 della superficie
```

Sommando i pesi di tutti i sessanta punti si ottiene $0{,}9975$, la massa dei
pesi: la superficie ferma il $99{,}75\%$ della luce, e il restante quarto di
punto percentuale passa oltre. Il residuo è un effetto fisico, non un errore di
calcolo. La luce che attraversa un mezzo torbido, infatti, non si spegne di
colpo: a ogni tratto percorso diminuisce di una frazione fissa, e dopo molti
tratti ne resta sempre una piccola parte, mai zero.

Il valore si può ricavare anche a mano. La densità del campione sulla
superficie è $60$ e il suo spessore $0{,}1$ metri, e il loro prodotto,
$60 \times 0{,}1 = 6$, dice quante volte la luce viene ridotta. Ogni riduzione
la porta a $0{,}368$ di quello che era: è la frazione che la legge di
Beer-Lambert lascia passare per ogni unità di quel prodotto, cioè $1/e$,
l'inverso del numero di Nepero. Sei riduzioni, quindi, portano la luce a
$0{,}368$ elevato alla sesta, cioè a $0{,}0025$, un quattrocentesimo: è il
quarto di punto percentuale che passa oltre la superficie.

Il codice non ha mai calcolato a che distanza si trova la superficie, eppure la
si può ricavare dai pesi: basta sommare le distanze dei sessanta punti, ciascuna
moltiplicata per il peso del suo punto. I punti con peso zero non
contribuiscono, quello sulla superficie ha quasi tutto il peso, e il risultato è
$3{,}99$ metri. In questo modo un campo di radianza fornisce, senza calcoli
aggiuntivi, anche una mappa di profondità.

Il risultato però non è quattro, ed è qui che è facile sbagliare. I pesi sommano
a $0{,}9975$ e non a uno, quindi quella somma non è ancora una media. Per
ottenere la media bisogna dividerla per il totale dei pesi: $3{,}99 / 0{,}9975$
dà $4{,}00$ metri, cioè la posizione della superficie. Chi tralascia questa
divisione ottiene mappe di profondità sistematicamente più corte del vero, tanto
più corte quanto più la scena è semitrasparente.

Se invece non c'è nessuna superficie, come nel caso della nebbia, il punto che
conta di più ha peso $0{,}044$, contro lo $0{,}9975$ della superficie: nessun
punto prevale, e il contributo si distribuisce su tutto il raggio. È il segno
numerico di un mezzo torbido, dove non c'è un muro, e spiega perché questi
metodi rendono bene il fumo e la foschia, che una superficie fatta di triangoli
non saprebbe rappresentare.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un campo di radianza non è un elenco di triangoli, ma la risposta a una
  domanda: «in questo punto, visto da questa direzione, di che colore è la
  materia, e quanto è solida?». In NeRF a rispondere è una piccola rete,
  addestrata soltanto su quella scena: alla fine dell'addestramento, quella rete
  *è* quella scena.
- Il colore di un pixel si ottiene lanciando un raggio e sommando i colori dei
  punti che incontra, ciascuno secondo il suo peso: conta poco un punto
  trasparente, e conta poco anche un punto che sta dietro a qualcosa di opaco. È
  lo stesso effetto di più veline sovrapposte, o della nebbia.
- Per ogni passaggio si sa dire come cambierebbe il risultato se cambiasse un
  numero: per questo basta confrontare il pixel calcolato con la foto vera e
  correggere all'indietro. Nessuno indica mai alla rete dove sono le superfici:
  la forma emerge da sola, perché la rete trova la più semplice fra quelle che
  si accordano con tutte le fotografie. Non c'è però alcuna garanzia, e dove le
  foto sono poche la rete può sbagliare.
- Se la rete riceve soltanto le coordinate, la scena appare sfocata: bisogna
  fornirle molte onde calcolate da quelle coordinate, sempre più fitte, in modo
  che due punti vicini smettano di somigliarsi. È la stessa formula della
  codifica posizionale dei Transformer, usata per un altro scopo.
- I tempi sono crollati in due modi. Il primo affianca alla rete i foglietti di
  una griglia, una tabella di numeri indicizzata per posizione, in modo che la
  rete possa essere minuscola. Il secondo smette di cercare la materia lungo i
  raggi e la rappresenta come milioni di granelli sfumati da proiettare sullo
  schermo (un lavoro che le schede grafiche fanno da trent'anni), ma occupa
  molta più memoria.
- Serve sapere dove si trovava e in che direzione guardava ogni fotocamera, e lo
  si ricava con i metodi della sezione su geometria e profondità: se quelle
  posizioni sono sbagliate, il risultato non è soltanto impreciso, ma diventa
  una nuvola confusa.
- Questi metodi non capiscono la scena, ma sanno rifarne l'aspetto: non sanno
  che c'è una sedia, né che il tavolo continua dietro il vaso.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un campo di radianza rappresenta una scena come una *funzione*
  $(\mathbf{x}, \mathbf{d}) \mapsto (\mathbf{c}, \sigma)$, e non come un elenco
  di triangoli; la funzione è continua, non ha una griglia ed è addestrata su
  una scena sola.
- Il colore di un pixel si ottiene per composizione volumetrica lungo un
  raggio, $\hat{C} = \sum_i T_i \alpha_i \mathbf{c}_i$, che discende dalla legge
  di Beer-Lambert e coincide con l’$\alpha$-blending della grafica. I pesi
  $w_i = T_i \alpha_i$ forniscono senza calcoli aggiuntivi anche la profondità,
  a patto di ricordare che la somma pesata delle profondità va normalizzata per
  la massa dei pesi.
- Tutta la catena è differenziabile, quindi basta confrontare i pixel resi con
  le foto vere. Nessuno supervisiona la geometria, che emerge da sola come la
  spiegazione più semplice coerente con tutte le immagini insieme, senza
  garanzia di unicità (*shape-radiance ambiguity*).
- Senza codifica posizionale il metodo produce nebbia, a causa dello *spectral
  bias*, lo stesso limite che si incontrerà con le PINN. La soluzione ha la
  forma sinusoidale della codifica posizionale dei Transformer, ma un altro
  scopo: rendere rappresentabili le alte frequenze di una funzione continua.
- Il costo è crollato in due passi: prima spostando la rappresentazione dai pesi
  a una struttura dati addestrabile (Instant-NGP, codifica hash
  multirisoluzione), poi passando dai raggi alle gaussiane (3D Gaussian
  Splatting). Quest'ultimo rasterizza invece di eseguire un *ray marching* e
  rende in tempo reale, ma linearizza localmente la prospettiva e occupa
  centinaia di megabyte per scena.
- Le pose delle fotocamere restano l'ingresso dei metodi che ottimizzano una
  scena alla volta, e si ricavano con la *structure from motion*: la geometria
  classica è diventata l'infrastruttura di questi metodi.
- Questi metodi non capiscono la scena, ma sanno rigenerarne l'aspetto: sono
  un'interpolazione eccellente fra le viste osservate, e non un modello del
  mondo.
```

`````

NeRF e lo splatting rispondono alla domanda di che aspetto abbia una scena vista
da un altro punto. Il {doc}`trasferimento di stile <style-transfer>` pone una
domanda diversa: che aspetto avrebbe la stessa foto se l'avesse dipinta qualcun
altro. Per rispondere usa una rete che non ricostruisce niente e serve soltanto
a guardare.
