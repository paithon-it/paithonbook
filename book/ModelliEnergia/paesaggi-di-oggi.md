---
titolo_ricerca: "Modelli a energia oggi: dove sono tornati"
descrizione: "Dove vivono oggi i modelli a energia: sulle immagini in modo
  dichiarato, in due ritorni non dichiarati, e le quattro rinunce che hanno
  accettato."
---
# Paesaggi di oggi

Le reti di Hopfield non si usano più, e nemmeno le macchine di Boltzmann
ristrette (RBM) descritte nella sezione sulle {doc}`macchine di Boltzmann
</ModelliEnergia/boltzmann>`. Sarebbe facile archiviare l'energia come una
parte ormai chiusa della storia del deep learning, ma sarebbe un errore: il
modo di ragionare che la accompagna è sopravvissuto, e oggi lo si ritrova in
tre ambiti di ricerca. Nel primo il legame è dichiarato, perché sono i
ricercatori stessi a scrivere «modello a energia» nel titolo dei loro lavori.
Negli altri due non lo è: i generatori di immagini e le memorie associative di
oggi usano lo stesso linguaggio senza nominarlo.

## Il ritorno dichiarato: modelli a energia sulle immagini

L'idea di affidare a una rete convoluzionale il calcolo dell'energia di
un'immagine, e di campionare le immagini con la dinamica di Langevin, risale al
2016, a Jianwen Xie e colleghi {cite}`xie2016theory`. Il ritorno su larga scala
arriva nel 2019 con Yilun Du e Igor Mordatch. I due mostrano che un modello a
energia (in inglese *energy-based model*, abbreviato in **EBM** nella
letteratura) si può addestrare su CIFAR-10, un archivio di fotografie a colori
di animali e mezzi di trasporto, e poi anche sulle immagini di ImageNet
{cite}`du2019implicit`. Gli strumenti sono quelli descritti nella
{doc}`sezione sulla funzione di partizione
</ModelliEnergia/oltre-la-partizione>`, con alcuni accorgimenti da cui dipende
la riuscita.

Le immagini ottenute sono migliori di quelle dei modelli che calcolano
esplicitamente la probabilità dei dati, si avvicinano a quelle delle GAN più
semplici e restano lontane da quelle delle migliori. Il valore del lavoro,
però, sta altrove: mostra che la famiglia dei modelli a energia è ancora viva,
e mette in luce la proprietà che la caratterizza. Un solo modello serve infatti
a più compiti: generare immagini, completare quelle a cui manca una parte,
segnalare ciò che è fuori posto e combinare concetti diversi sommando i
rispettivi paesaggi.

`````{tab} Elementare

Una rete convoluzionale, come quelle del {doc}`capitolo sul deep learning
</DeepLearning/overview>`, assegna un numero a ogni immagine. Il paesaggio non
è disegnato da nessuna parte: esiste soltanto nel senso che la rete, per ogni
immagine che riceve, sa dire a quale altezza si trova. Il modello produce da sé
anche le risposte sbagliate sotto cui alzare il terreno: lascia rotolare qualche
pallina giù per il paesaggio, scuotendola con un po’ di rumore. Le palline di Du
e Mordatch, però, fanno passi lunghi e tremano pochissimo, molto meno di quanto
richiederebbe la dinamica di Langevin, e si fermano dopo qualche decina di
passi. Il loro percorso, più che un cammino che visita ogni zona del paesaggio
nella giusta proporzione, è una discesa con un filo di rumore.

Quella rete va tenuta a freno, perché non dia altezze enormi e le
palline non schizzino via. Le palline, poi, non ripartono da capo ogni volta:
restano in un cesto e riprendono da dove erano arrivate, e ogni tanto se ne
aggiunge qualcuna nuova. È il sogno persistente della macchina di Boltzmann,
quello che non viene mai interrotto, undici anni dopo e su fotografie a colori
anziché su minuscole cifre in bianco e nero.

Combinare due concetti è la proprietà più bella di questi modelli, e la meno
ovvia. Si prende il paesaggio di «giovane» e quello di «sorridente», e si
sommano le due altezze punto per punto. Una faccia giovane e imbronciata si
trova a 3 nel primo paesaggio e a 10 nel secondo, quindi nella somma sta a 13,
su una cima. Una faccia giovane e sorridente si trova a 3 e a 2, e nella somma
sta a 5, ancora in una valle. Nel paesaggio somma restano dunque
soltanto le valli che le due richieste hanno in comune, e cercarne il punto più
basso equivale a cercare una faccia giovane *e* sorridente.

Che 13 sia una cima e 5 una valle si giudica confrontando i punti dello stesso
paesaggio: contano i confronti, non i numeri presi da soli. Per sommare due
paesaggi non serve misurarli, perché le palline avvertono soltanto la pendenza
della somma.

`````

`````{tab} Superiore

Sia $E_\theta(\mathbf{x})$ l'energia, calcolata da una rete convoluzionale. I
campioni della fase negativa si ottengono con una discesa rumorosa

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \lambda\, \nabla_{\mathbf{x}} E_\theta(\mathbf{x}_k)
+ \boldsymbol{\omega}_k,
\qquad \boldsymbol{\omega}_k \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}),
$$

con passo e rumore scelti indipendentemente l'uno dall'altro ($\lambda = 10$,
$\sigma = 0{,}005$), mentre la dinamica di Langevin li lega con
$\lambda = \epsilon/2$ e $\sigma = \sqrt{\epsilon}$. Con questa scelta la catena
è una discesa del gradiente perturbata da un rumore molto piccolo, interrotta
dopo qualche decina di passi, e di conseguenza non campiona $p_\theta$. Per
renderla stabile servono una normalizzazione spettrale su ogni strato e una
penalità $L^2$ sulla grandezza delle energie: senza queste due misure la catena
diverge. Le catene ripartono per il 95% da un serbatoio di campioni passati e
per il 5% da rumore uniforme {cite}`du2019implicit`. Si tratta della persistent
contrastive divergence {cite}`tieleman2008training`, con un serbatoio di
campioni al posto dell'insieme fisso di catene persistenti. Erik Nijkamp e
colleghi seguono la strada opposta: usano catene corte che ripartono sempre
dal rumore, senza serbatoio, e studiano il generatore che ne risulta come un
oggetto a sé stante, lo *short-run MCMC* {cite}`nijkamp2019learning`.

La composizione di concetti è un **prodotto di esperti** (*product of experts*)
nel senso di Hinton {cite}`hinton2002training`: dati $K$ concetti con energie
$E_k$,

$$
E(\mathbf{x}) = \sum_{k=1}^{K} E_k(\mathbf{x})
\quad\Longleftrightarrow\quad
p(\mathbf{x}) \propto \prod_{k=1}^{K} e^{-E_k(\mathbf{x})},
$$

una densità che è alta soltanto dove sono alti tutti i fattori, cioè una
congiunzione dei concetti.

La funzione di partizione del prodotto non coincide con il prodotto delle
funzioni di partizione dei fattori. Tuttavia né l’$\arg\min$ né la dinamica di
Langevin hanno bisogno di conoscerla: basta il gradiente dell'energia somma,
$\nabla_{\mathbf{x}} E = \sum_k \nabla_{\mathbf{x}} E_k$.

`````

[Generare, completare e combinare si riducono dunque a una sola operazione, la
discesa verso il basso nel paesaggio]{.pt-matita}; per segnalare ciò che è
fuori posto, invece, si legge l'altezza del punto. Quando si scende, non si
cerca il punto più basso di tutti, che darebbe sempre la stessa risposta: si
scende aggiungendo rumore a ogni passo, come nella via del campionamento, e
partendo da punti diversi, così che ogni volta si arriva in una valle diversa.
Da un compito all'altro cambia soltanto il vincolo sotto cui avviene la
discesa.

Nel 2020 Will Grathwohl e colleghi prendono alla lettera un'interpretazione
già contenuta nella {doc}`cornice di LeCun
</ModelliEnergia/energia-come-compatibilita>`, secondo cui un classificatore è
un modello a energia. Ne ricavano una conseguenza: i punteggi che il
classificatore assegna alle classi definiscono anche una densità sulle
immagini, e questa densità si può addestrare insieme al classificatore
{cite}`grathwohl2020your`.

`````{tab} Elementare

Una rete che classifica immagini produce, per ogni immagine, alcuni numeri, uno
per classe, ciascuno tanto più alto quanto più la rete ritiene probabile quella
classe. Di solito la *softmax* li trasforma in percentuali che sommano a cento,
accentuando il più alto; poi si legge la classe vincente e il resto si scarta.

Così si scarta più di quanto sembri. Le percentuali dipendono soltanto
dalle *differenze* fra i punteggi, non dalla loro grandezza: i punteggi 8, 2, 1
e 9, 3, 2 danno le stesse percentuali (99,7%, 0,2%, 0,1%), perché i secondi sono
i primi aumentati tutti di uno. Eppure i secondi sono più forti dei primi, e con
le percentuali questa forza va persa.

Recuperarla è semplice: al punteggio più alto si aggiunge una correzione, che
dipende da quanto gli altri punteggi gli stanno vicini. Con 8, 2, 1 gli altri
due sono lontanissimi e la correzione è quasi nulla: il risultato è 8,003, in
pratica il massimo stesso. Con 8, 7, 7 gli altri sono a un passo e la correzione
pesa: il risultato è 8,55.

Il calcolo si può rifare con una calcolatrice scientifica. Per ogni punteggio
diverso dal più alto si eleva $e$ alla sua distanza da quest'ultimo, presa con
il segno meno; poi si sommano i risultati, si aggiunge 1 e si prende il
logaritmo naturale del totale (il tasto «ln»). Con 8, 2, 1 la somma è $e^{-6} +
e^{-7} \approx 0{,}003$, e il logaritmo di 1,003 è 0,003; con 8, 7, 7 la somma
è $e^{-1} + e^{-1} \approx 0{,}74$, e il logaritmo di 1,74 è 0,55. Il punteggio
corretto misura quanto forte «grida» l'immagine: tre voci che gridano insieme
fanno più chiasso di una sola.

Resta da capire perché questo grido dovrebbe dire se l'immagine è *tipica*. La
rete ha imparato i suoi punteggi sulle immagini vere, e davanti a queste grida
forte; davanti a qualcosa che non ha mai visto, nessuna classe si accende, e i
punteggi restano tutti deboli. Il grido finisce così per indicare quanto
l'immagine somiglia a ciò che la rete conosce, e non a quale classe appartiene.
Nessuno però aveva chiesto alla rete di misurarlo: l'addestramento guardava
soltanto le differenze, e il volume è cresciuto da sé. Poiché nel paesaggio dei
modelli a energia le cose sensate stanno in basso, l'energia è quel grido con il
segno cambiato: un'immagine che grida forte sta in fondo a una valle, una che
non grida sta in cima.

Al grido non si può chiedere, invece, quanto sia probabile l'immagine.
Confrontare il grido di due immagini si può sempre; una probabilità vera
richiede la pioggia raccolta da tutto il paesaggio. Se il paesaggio, man mano
che ci si allontana, continua a scendere senza mai toccare un fondo, quella
pioggia è infinita, e una percentuale di un totale infinito non ha senso. E
nessuno garantisce che il paesaggio di una rete qualunque non sia di questo
tipo.

Grathwohl e colleghi addestrano la stessa rete a fare bene tutte e due le cose:
riconoscere la classe e, insieme, dare energia bassa alle immagini plausibili.
Ottengono così un classificatore che sbaglia con più prudenza: quando è incerto
lo dice, riconosce le cose che non ha mai visto ed è più difficile da ingannare
con immagini manipolate.

Il secondo compito, però, si insegna facendo rotolare palline giù per il
paesaggio, come nella via del campionamento, e ogni tanto le palline scappano in
regioni dove il paesaggio non ha ancora preso forma. Per questo chiedere alla
rete le due cose insieme rende l'addestramento fragile: è un difetto comune a
tutta la famiglia dei modelli a energia, non di questo modello in particolare.

`````

`````{tab} Superiore

Sia $f_\theta(\mathbf{x}) \in \mathbb{R}^K$ il vettore dei logit di un
classificatore a $K$ classi. L'interpretazione usuale dei logit è la
distribuzione condizionata
$p_\theta(y \mid \mathbf{x}) = \operatorname{softmax}(f_\theta(\mathbf{x}))_y$.
Grathwohl e colleghi osservano che gli stessi logit definiscono anche una
densità congiunta, se si pone
$E_\theta(\mathbf{x}, y) = -f_\theta(\mathbf{x})[y]$:

$$
p_\theta(\mathbf{x}, y) = \frac{e^{f_\theta(\mathbf{x})[y]}}{Z(\theta)},
\qquad
p_\theta(\mathbf{x}) = \sum_{y} p_\theta(\mathbf{x}, y)
= \frac{e^{\operatorname{logsumexp}_y f_\theta(\mathbf{x})[y]}}{Z(\theta)},
$$

dove $\operatorname{logsumexp}_y f[y] = \log \sum_y e^{f[y]}$ è il massimo
«ammorbidito» dei logit (non è mai minore del logit più grande, e lo supera
tanto più quanto più gli altri logit gli sono vicini, fino a $\log K$ quando
sono tutti uguali). Ne segue l'energia marginale
$E_\theta(\mathbf{x}) = -\operatorname{logsumexp}_y f_\theta(\mathbf{x})[y]$
{cite}`grathwohl2020your`.

Se in un classificatore addestrato nel modo usuale questa energia non si osserva
mai, la ragione sta nei gradienti: la softmax è invariante per traslazione dei
logit, quindi la cross-entropy non vincola il loro livello assoluto, che resta
libero. L'informazione, d'altra parte, è presente. Weitang Liu e colleghi
mostrano nel 2020 che il logsumexp di una rete addestrata nel modo usuale si usa
così com'è per riconoscere i dati fuori distribuzione {cite}`liu2020energy`.
Manca soltanto un termine dell'obiettivo che chieda a questa energia di essere
sensata.

Il **JEM** (*Joint Energy-based Model*) aggiunge proprio questo termine, e
massimizza la log-verosimiglianza congiunta nella forma
$\log p_\theta(\mathbf{x}, y) =
\log p_\theta(y \mid \mathbf{x}) + \log p_\theta(\mathbf{x})$.
Il primo termine è la consueta cross-entropy cambiata di segno; il secondo è un
EBM addestrato con la dinamica di Langevin e un serbatoio di campioni, come in
{cite}`du2019implicit`. Resta una riserva sulla funzione di partizione:
$Z(\theta)$ esiste solo se l'integrale
$\int \sum_y e^{f_\theta(\mathbf{x})[y]}\, d\mathbf{x}$ converge, e per una
rete convoluzionale qualunque nessuno lo garantisce. L'interpretazione «un
classificatore è un'energia» vale sempre, mentre la densità che ne deriva vale
sotto condizione. Gli autori ottengono un classificatore con calibrazione
migliore, rilevamento dei dati fuori distribuzione più affidabile e maggiore
robustezza agli attacchi avversari, ma con un addestramento più fragile, difetto
ereditato da tutta la famiglia.

`````

## I due ritorni non dichiarati

Il primo dei due ritorni, già incontrato nella sezione {doc}`Oltre la partizione
</ModelliEnergia/oltre-la-partizione>`, è anche il legame più solido: i modelli
di diffusione sono modelli a energia che hanno smesso di dichiararlo. Si
addestrano con il compito della seconda via, «indovina il rumore che ti ho
aggiunto» {cite}`vincent2011connection`: come quella via rinunciano alle
probabilità e imparano soltanto lo score, cioè la pendenza del paesaggio. A
differenza di essa, però, imparano la pendenza di una successione di paesaggi,
uno per ogni livello di rumore. Per generare un'immagine compiono una discesa
rumorosa che li attraversa uno dopo l'altro, affine alla dinamica di Langevin
{cite}`song2021score`.

`````{tab} Elementare

Un modello di diffusione parte da un'immagine di puro rumore e la porta
attraverso mille gradi di sporco, dal più alto al più basso. A ogni grado
corrisponde un paesaggio diverso. Quando l'immagine è ancora tutta rumore il
paesaggio è liscio, con poche valli larghe in cui è difficile sbagliare
direzione; man mano che lo sporco diminuisce il paesaggio diventa più
dettagliato, con valli più strette, quelle che distinguono un volto da un altro.

Ogni passo si compone di tre operazioni, le stesse descritte nel
{doc}`capitolo sulla diffusione </ModelliDiffusione/come-funziona>`. Prima si
cancella una scheggia dello sporco, quella che la rete indica: è la discesa
lungo la pendenza del paesaggio di quel grado. Poi si moltiplica tutta
l'immagine per un numero appena maggiore di uno. All'andata, infatti, mentre la
si sporcava, la si rimpiccioliva un poco a ogni passo, e al ritorno va riportata
alla sua dimensione; l'ingrandimento riguarda insieme il disegno e lo sporco che
lo copre. Infine si getta sull'immagine una manciata di rumore appena
sorteggiato, che fa da scossa.

Lo sporco non se ne va un velo alla volta. La manciata è molto più grande della
scheggia, eppure lo sporco diminuisce: la scheggia punta sempre dalla parte
giusta, mentre le manciate, sorteggiate ogni volta in una direzione diversa, a
lungo andare si annullano a vicenda.

È la pallina della dinamica di Langevin, spinta verso valle e scossa nello
stesso tempo, con una sola differenza: il paesaggio sotto di lei cambia a ogni
passo, dal più liscio al più dettagliato. Questo cambiamento rimedia al problema
della via del campionamento. In un paesaggio dettagliato, con valli strette e
creste alte, una pallina resterebbe prigioniera vicino al punto in cui è
caduta, per quanto la si scuota. Partendo invece dal paesaggio liscio, dove le
valli sono larghe e si passa dall'una all'altra, la pallina raggiunge prima la
regione giusta, e solo dopo, quando il paesaggio si fa dettagliato, arriva ai
particolari.

`````

`````{tab} Superiore

Consideriamo un passo del campionatore di DDPM, con
$\bar\alpha_t = \prod_{s \le t} \alpha_s$ e la notazione del
{doc}`capitolo sulla diffusione </ModelliDiffusione/come-funziona>`, che indica
con $\beta_t$ la quantità $1 - \alpha_t$ (qui la lettera $\beta$ resta
riservata alla temperatura inversa delle reti di Hopfield). Il passo è

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}} \Big( \mathbf{x}_t
- \frac{1 - \alpha_t}{\sqrt{1 - \bar\alpha_t}}\,
\boldsymbol{\varepsilon}_\theta(\mathbf{x}_t, t) \Big)
+ \sigma_t\, \mathbf{z},
\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$

La rete predice il rumore, e il rapporto
$\boldsymbol{\varepsilon}_\theta / \sqrt{1 - \bar\alpha_t}$ approssima
$-\nabla_{\mathbf{x}} \log q_t$, cioè $+\nabla_{\mathbf{x}} E_t$, dove
$E_t = -\log q_t$ è l'energia della densità dei dati al livello di rumore $t$.
Sostituendo si ottiene

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}} \Big( \mathbf{x}_t
- (1 - \alpha_t)\, \nabla_{\mathbf{x}} E_t(\mathbf{x}_t) \Big)
+ \sigma_t\, \mathbf{z}:
$$

una discesa sull'energia del livello $t$ con passo $1 - \alpha_t$, una
riscalatura per $1/\sqrt{\alpha_t} > 1$, che inverte l'attenuazione dell'andata
e ingrandisce insieme segnale e disturbo, e l'aggiunta di nuovo rumore
gaussiano. Si tratta di un passo di tipo Langevin in cui l'energia cambia a ogni
passo, dalla più liscia ($t = T$) alla più dettagliata ($t = 1$); per quasi
tutto il percorso, inoltre, il rumore iniettato supera di parecchie volte la
correzione, come mostrano le misure del capitolo sulla diffusione. Song ed Ermon
{cite}`song2019generative` propongono di percorrere una scala di livelli di
rumore, con una dinamica di Langevin per ciascun livello: è una ricottura in cui
a diminuire è il rumore anziché la temperatura. La ragione è quella della legge
di Kramers: ai livelli di rumore alti le barriere fra le valli sono basse e la
catena le scavalca in fretta, e quando il paesaggio si fa dettagliato la catena
si trova già nella regione giusta.

`````

Resta la differenza con un modello a energia dichiarato, quella illustrata
dalle quattro frecce disposte in tondo: un modello di diffusione impara le
frecce (lo score) e non l'altezza (l'energia), e nessuno garantisce che le
frecce siano la pendenza di un paesaggio vero.

Il secondo ritorno è più sorprendente, perché ricollega i modelli a energia
all'architettura del {doc}`capitolo sui Transformer </Transformers/overview>`,
su cui sono costruiti i modelli di linguaggio. Le reti di Hopfield di oggi non
sono più quelle del 1982: i neuroni non sono soltanto accesi o spenti, e la
formula dell'energia è stata riscritta in tre tappe. La prima si deve a Dmitry
Krotov e allo stesso Hopfield, nel 2016 {cite}`krotov2016dense`, la seconda a
Mete Demircigil e colleghi, l'anno dopo {cite}`demircigil2017model`, e la terza
a Hubert Ramsauer e colleghi, nel 2021 {cite}`ramsauer2021hopfield`. L'ultima
tappa porta a una scoperta: [il calcolo con cui una di queste memorie richiama
un ricordo è, a tre condizioni, lo stesso con cui un Transformer presta
attenzione]{.pt-matita}. Il titolo dell'articolo, *Hopfield Networks is All You
Need* («le reti di Hopfield sono tutto ciò che serve»), riprende quello del
lavoro che nel 2017 ha introdotto i Transformer, *Attention Is All You Need*
{cite}`vaswani2017attention`.

`````{tab} Elementare

Nella rete del 1982 ogni ricordo abbassa il paesaggio in proporzione al quadrato
della sua somiglianza con lo stato della rete: un ricordo che somiglia il doppio
scava quattro volte più a fondo. Se al posto del quadrato si mette una potenza
più alta, le valli dei ricordi diventano più strette e ripide, interferiscono
meno fra loro, e a parità di neuroni la rete può contenerne di più. Con il
quadrato, raddoppiando i neuroni raddoppiano anche i ricordi; con il cubo,
raddoppiando i neuroni i ricordi diventano quattro volte tanti. Spingendo l'idea
fino all'esponenziale, ogni due neuroni aggiunti il numero di ricordi che la
rete può contenere quasi raddoppia, come accade a un capitale con gli interessi
composti.

Quando i neuroni, invece di essere accesi o spenti, possono assumere valori
qualsiasi, il richiamo diventa un procedimento già descritto nel
{doc}`capitolo sui Transformer </Transformers/overview>`. Lo stato di partenza,
la domanda posta alla memoria, viene confrontato con tutti i ricordi in
archivio, e ciascun ricordo riceve un punteggio di somiglianza. La softmax
trasforma poi i punteggi in pesi che sommano a uno, accentuando il più alto, e
il nuovo stato è la media dei ricordi, ciascuno preso con il proprio peso. È
l'attenzione: la domanda è la *query*, i ricordi in archivio sono le *key*, e
ciò che si restituisce sono i *value*. Perché il richiamo coincida con
l'attenzione servono tre condizioni. La prima è fermarsi dopo un solo passo,
invece di continuare a scendere fino in fondo come farebbe una rete di
Hopfield. La seconda è fissare la temperatura al numero per il quale i
Transformer dividono i loro punteggi, la radice quadrata del numero di
componenti dei vettori. La terza è un'ultima moltiplicazione che trasformi i
ricordi grezzi, cioè le key, nei value.

La sorpresa arriva quando si guarda con questa lente dentro un modello di
linguaggio già addestrato. In ogni strato l'attenzione è svolta da parecchie
copie che lavorano in parallelo, le teste. Nei primi strati quasi nessuna testa
richiama un ricordo solo: ciascuna fa la media di moltissimi ricordi. Negli
strati successivi la media si restringe, a metà della rete qualche testa arriva
vicino a un ricordo singolo, e negli ultimi strati si torna a medie su piccoli
gruppi di ricordi. La discesa avviene sempre; il punto d'arrivo è un ricordo
preciso solo quando i ricordi sono ben separati fra loro.

`````

`````{tab} Superiore

Siano $M$ ricordi $\boldsymbol{\xi}^\mu$, disposti nelle righe di
$\boldsymbol{\Xi} \in \mathbb{R}^{M \times d}$ (nel caso binario $d = N$, il
numero dei neuroni), e sia $\mathbf{s}$ lo stato. L'intera famiglia di reti si
scrive con una funzione di interazione $F$:

$$
E(\mathbf{s}) = -\sum_{\mu=1}^{M} F\big(\boldsymbol{\xi}^\mu \cdot \mathbf{s}\big).
$$

Con $F(x) = x^2/(2N)$ e stati in $\{-1, +1\}^N$ si ritrova la rete del 1982,
nella forma di Hebb, a meno della costante $M/2$. Con $F(x) = x^n$ si ottiene
la memoria densa di Krotov e Hopfield, la cui capienza cresce come $N^{n-1}$
{cite}`krotov2016dense`; con $F(x) = e^x$ quella di Demircigil e colleghi, che
memorizza $M = e^{\alpha N}$ ricordi per ogni $\alpha < \tfrac{1}{2}\ln 2$
{cite}`demircigil2017model`. Ramsauer e colleghi estendono gli stati ai numeri
reali, prendono il logaritmo della somma esponenziale e aggiungono un termine
quadratico che mantiene lo stato limitato {cite}`ramsauer2021hopfield`:

$$
E(\mathbf{s}) = -\frac{1}{\beta} \log \sum_{\mu=1}^{M}
e^{\beta\, \boldsymbol{\xi}^\mu \cdot \mathbf{s}}
+ \frac{1}{2}\, \mathbf{s}^\top \mathbf{s} + \text{cost.},
\qquad
\mathbf{s}^{\text{nuovo}} = \boldsymbol{\Xi}^\top
\operatorname{softmax}\!\big(\beta\, \boldsymbol{\Xi}\, \mathbf{s}\big),
$$

dove $\beta$ è la temperatura inversa. L'aggiornamento è un passo della
procedura concavo-convessa (*concave-convex procedure*, CCCP): non fa mai
aumentare $E$ e converge a un punto stazionario. Con i ricordi ben separati
basta un passo, e la capienza cresce in modo esponenziale con $d$. Un passo
richiede $O(Md)$ operazioni: la capienza è esponenziale nella dimensione, mentre
il tempo resta lineare nel numero di ricordi. Disponendo gli stati come righe di
una matrice di query $\mathbf{Q}$, con $\mathbf{K} = \boldsymbol{\Xi}$ e
$\beta = 1/\sqrt{d_k}$, un passo è
$\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\,\mathbf{K}$, che
diventa la *scaled dot-product attention*
$\operatorname{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\,\mathbf{V}$
quando una proiezione lineare porta i ricordi nei value. Gli autori classificano
infine i punti fissi delle teste di BERT: nei primi strati prevalgono medie
globali su moltissimi pattern, negli strati intermedi stati metastabili stretti,
fino al quasi richiamo di un pattern solo, e negli ultimi strati stati
metastabili di ampiezza media.

`````

## Le quattro rinunce

Chi ha seguito le conferenze di Yann LeCun degli ultimi anni (ad esempio il
keynote di AAAI del febbraio 2024) conosce la sua diapositiva delle
raccomandazioni. La diapositiva elenca quattro cose da abbandonare, «almeno in
parte, o da ridurre al minimo», per arrivare a un'intelligenza artificiale di
livello umano, e per ciascuna propone un'alternativa. L'argomentazione completa
sta nel documento programmatico del 2022 {cite}`lecun2022path`. Le quattro
rinunce sono la mappa del programma di ricerca di cui i modelli a energia fanno
parte, e tre di esse riguardano argomenti già incontrati.

```{figure} ../figures/quattro-rinunce.svg
:name: fig-quattro-rinunce
:alt: Quattro righe affiancate, sotto le intestazioni «abbandonare» e «in favore di». A sinistra, in terracotta e precedute da un simbolo di divieto, le cose a cui rinunciare: modelli generativi, modelli probabilistici, metodi contrastivi, reinforcement learning. A destra, in teal e raggiunte da una freccia, le alternative proposte: architetture a incorporamento congiunto, modelli a energia, metodi regolarizzati, controllo predittivo su modello. Sotto ciascuna alternativa, in piccolo e in grigio, una riga che dice dove il libro la tratta o in che cosa consiste.
:width: 92%

Le quattro rinunce che ricorrono nelle conferenze di LeCun, ridisegnate. In
parole: via i modelli che rifanno il dato pezzo per pezzo, meglio reti che si
limitano a confrontare due riassunti; via le probabilità, meglio l'energia;
via il mostrare al modello anche gli esempi sbagliati perché impari a
respingerli, meglio costruirlo in modo che non possa dire di sì a tutto; via
l'imparare per tentativi, meglio pianificare dentro un modello del mondo.
L'argomento esteso è in *A Path Towards Autonomous Machine Intelligence*,
il documento programmatico di LeCun del 2022; la riga sulle probabilità è la
tesi dei modelli a energia.
```

Le quattro righe della {numref}`fig-quattro-rinunce` non poggiano sullo stesso
fondamento. La riga sulle probabilità poggia sulla funzione di partizione;
quella sui metodi contrastivi è una scommessa sul loro comportamento in alta
dimensione; quella sul reinforcement learning si fonda su un calcolo della
quantità di informazione, misurata in bit; quella sui modelli generativi è una
previsione sul futuro della ricerca, ed è la più discussa. Le esaminiamo in
quest'ordine, dalla più solida alla meno solida.

La riga sulle probabilità chiede di sostituire il modello probabilistico con
l'energia. Il suo argomento tecnico è il più solido dei quattro, ma vale sotto
una condizione. Per un'energia scelta senza vincoli sull'architettura, misurare
il paesaggio intero, cioè calcolare la funzione di partizione che trasforma le
altezze in probabilità, è fuori portata, e moltissimi compiti non l'hanno mai
richiesta. Esistono modelli che la calcolano esattamente, accettando dei
vincoli sulla forma della rete: i modelli di linguaggio autoregressivi, ad
esempio, sono modelli probabilistici e funzionano benissimo.

La riga sui metodi contrastivi chiede di abbandonarli in favore di quelli
regolarizzati, ed è la scelta discussa nella {doc}`cornice di LeCun
</ModelliEnergia/energia-come-compatibilita>`: mostrare al modello dei
controesempi, oppure costruirlo in modo che non possa dire di sì a tutto. La
questione è ancora aperta, e ci sono risultati a favore di entrambe le
posizioni. L'apprendimento contrastivo ha prodotto sistemi che funzionano molto
bene; chi sostiene l'alternativa scommette che non reggeranno il passaggio ai
video, dove le risposte possibili sono così numerose che nessuna quantità di
controesempi basterebbe a coprirle.

La riga sul reinforcement learning chiede di sostituirlo con il controllo
predittivo basato su modello. Nel lessico della {doc}`sezione sull'RL basato su
modello </DeepReinforcementLearning/model-based>`, vuol dire costruirsi un
modello del funzionamento del mondo e pianificare al suo interno, invece di
imparare per tentativi ed errori; ai tentativi si ricorre soltanto per
correggere il modello (o il giudice che dà il voto alle mosse) quando la
previsione sbaglia.

La ragione di questa riga sta in un calcolo, più che nella diapositiva. Quando
un sistema impara per tentativi, alla fine di ogni tentativo riceve una
correzione che consiste in una quantità sola: è andata bene oppure male. Quando
invece impara osservando, la correzione è grande quanto la porzione di mondo
che stava cercando di prevedere e, misurata in bit, può valere più di centomila
volte tanto. È l'argomento che LeCun riassume dicendo che l'apprendimento per
rinforzo è la «ciliegina sulla torta» {cite}`lecun2016cake`. Il
{doc}`dibattito sul rinforzo </AutoSupervisione/dibattito-rl>` lo discute nei
dettagli, calcolo compreso, insieme alle obiezioni dei suoi critici.

La riga sui modelli generativi è la più contestata. Chiede di rinunciare ai
modelli generativi in favore delle architetture a incorporamento congiunto,
cioè delle JEPA nominate nell’{doc}`apertura sui modelli a energia
</ModelliEnergia/overview>`, che confrontano due riassunti del mondo invece di
ridisegnarlo. È una tesi sul modo giusto di costruire un modello del mondo, e
non va letta come un verdetto sulla generazione in quanto tale, che i fatti
smentirebbero: mentre la diapositiva circolava, la ricerca sui modelli
generativi ha prodotto i generatori di immagini a diffusione e i modelli
linguistici che hanno cambiato il dibattito pubblico.

L'argomento di LeCun riconosce che quei sistemi funzionano. Sostiene però che
predire ogni pixel costringe la rete a dedicare i suoi neuroni e il suo
addestramento a dettagli che nessuno potrebbe indovinare, come la forma esatta
di una foglia mossa dal vento. Per prevedere il mondo, secondo LeCun, conviene
prevedere non i pixel ma il *riassunto* che la rete se ne costruisce. [È una
previsione sul futuro della ricerca, e come ogni previsione va tenuta distinta
dai risultati già acquisiti]{.pt-matita}. Il {doc}`capitolo sui world model
</WorldModels/overview>` la prende sul serio proprio perché la tratta in questo
modo: come una scommessa argomentata, con i suoi risultati e i suoi limiti, e
non come una profezia.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un paesaggio si può scavare anche su immagini vere, e allora un solo modello
  svolge quattro compiti: genera immagini, completa un'immagine a cui manca una
  parte, segnala ciò che è fuori posto e combina concetti. Per segnalare si
  legge l'altezza di un punto; gli altri tre compiti sono la stessa operazione:
  scendere verso il basso, con vincoli diversi, con un po’ di rumore e da
  partenze diverse, così che ogni volta si finisce in una valle diversa.
- Un classificatore è già un modello a energia senza saperlo. Dal più alto dei
  punteggi che assegna alle classi, corretto un poco verso l'alto quando anche
  gli altri gli stanno vicino, si ricava quanto l'immagine sia plausibile, e
  non a quale classe appartenga. Se lo si addestra a fare bene anche questo,
  diventa più prudente: dice quando è incerto, riconosce le cose mai viste ed è
  più difficile da ingannare, ma l'addestramento diventa fragile.
- I modelli di diffusione sono modelli a energia che non lo dichiarano.
  Imparano la pendenza di un paesaggio per ogni grado di sporco, e generano
  un'immagine scendendo, scossi dal rumore, lungo questa successione di
  paesaggi, dal più liscio (dove è difficile sbagliare direzione) al più
  dettagliato. Vale la riserva delle quattro frecce in tondo: imparano le
  pendenze, e nessuno garantisce che siano le pendenze di un paesaggio vero.
- Le reti di Hopfield di oggi conservano molti più ricordi di quelle del 1982,
  e il modo in cui li richiamano è, a tre condizioni, l'attenzione dei
  Transformer: la domanda posta alla memoria corrisponde a ciò che
  nell'attenzione decide a quali parole guardare. Guardando con questa lente
  dentro un modello di linguaggio vero si ha una sorpresa: nei primi strati
  quasi nessuna testa richiama un ricordo solo: quasi tutte fanno la media di
  moltissimi; più avanti la media si restringe, e solo a metà della rete
  qualche testa arriva vicino a un ricordo singolo.
- Le quattro rinunce proposte da Yann LeCun: abbandonare i modelli che
  ricostruiscono il dato pezzo per pezzo (meglio reti che si limitano a
  confrontare due riassunti, invece di ridisegnare ogni pixel); abbandonare le
  probabilità (meglio l'energia); smettere di mostrare al modello anche gli
  esempi sbagliati perché impari a respingerli (meglio costruirlo in modo che
  non possa dire di sì a tutto, come stringere la porta invece di istruire il
  buttafuori); smettere di imparare per tentativi (meglio pianificare dentro un
  modello del mondo). La rinuncia alle probabilità è la tesi dei modelli a
  energia, e vale per un paesaggio disegnato senza vincoli; quella ai modelli
  generativi resta una scommessa, e il capitolo sui world model la discute
  come tale.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Gli EBM sulle immagini {cite}`xie2016theory,du2019implicit` addestrano una
  rete come $E_\theta$, con campioni negativi ottenuti da una discesa rumorosa
  affine alla dinamica di Langevin (rumore scelto indipendentemente dal passo,
  catene corte) e un serbatoio persistente. Un solo modello genera, completa e
  rileva anomalie; può anche comporre concetti, perché sommare energie equivale
  a moltiplicare densità (un prodotto di esperti).
- JEM {cite}`grathwohl2020your`: i logit di un classificatore definiscono anche
  una densità sugli ingressi, con $E_\theta(\mathbf{x}) =
  -\operatorname{logsumexp}_y f_\theta(\mathbf{x})[y]$; la densità esiste se
  l'integrale di $e^{-E_\theta}$ converge. Addestrare la densità insieme al
  classificatore migliora calibrazione, rilevamento dei dati fuori
  distribuzione e robustezza, ma rende l'addestramento fragile.
- I modelli di diffusione sono modelli a energia che non lo dichiarano: si
  addestrano con una loss di denoising score matching (riponderata per livello
  di rumore), stimano il campo dello score
  $-\nabla_{\mathbf{x}} E_t(\mathbf{x})$ a ogni livello $t$ e campionano con
  una dinamica affine a quella di Langevin lungo la successione di energie,
  dalla più liscia alla più dettagliata. Vale la riserva enunciata nella
  sezione sulla partizione: imparano un campo vettoriale, e nessuno garantisce
  che sia il gradiente di una funzione.
- Le reti di Hopfield moderne sostituiscono il quadrato della sovrapposizione
  con una potenza $x^n$, con capienza $\propto N^{n-1}$
  {cite}`krotov2016dense`, o con un esponenziale, con capienza esponenziale
  {cite}`demircigil2017model`. Con stati continui la regola di aggiornamento
  coincide con la *scaled dot-product attention* {cite}`ramsauer2021hopfield`
  sotto tre condizioni: $\beta = 1/\sqrt{d_k}$ (la temperatura è il divisore
  $\sqrt{d_k}$ dell'attenzione, e $\beta$ il suo inverso), un solo passo di
  aggiornamento e una proiezione dei pattern sui value. Nelle teste di BERT il
  punto fisso è raramente un ricordo singolo: nei primi strati è una media su
  moltissimi pattern, negli strati intermedi compaiono stati metastabili
  stretti, fino al quasi richiamo di un ricordo solo, e negli ultimi prevalgono
  stati metastabili di ampiezza media.
- Le quattro rinunce presentate nelle conferenze di LeCun e argomentate in
  {cite}`lecun2022path`: generativo → incorporamento congiunto,
  probabilistico → energia, contrastivo → regolarizzato, RL → controllo
  predittivo. La rinuncia alle probabilità è la tesi dei modelli a energia, ed è
  solida per un'energia senza vincoli sull'architettura; quella al generativo
  resta una scommessa, e il {doc}`capitolo sui world model
  </WorldModels/overview>` la discute come tale.
```
`````

L'energia, in definitiva, è utile soprattutto come lente: è un punteggio di
compatibilità fra due cose, basso quando stanno bene insieme, che non occorre
trasformare in una probabilità. Resta aperta la domanda che questi modelli hanno
incontrato a ogni passo: che cosa tiene alto il resto del paesaggio, cioè dove
si trovano i controesempi, e che cosa impedisce al modello di dire sì a tutto.
Il {doc}`capitolo sull'auto-supervisione </AutoSupervisione/overview>` riparte
da questa domanda e dedica una sezione intera al {doc}`collasso
</AutoSupervisione/collasso-e-misura>`, la risposta sbagliata più comoda.
