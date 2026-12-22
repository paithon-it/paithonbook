---
titolo_ricerca: "Macchine di Boltzmann e contrastive divergence"
descrizione: "Come le macchine di Boltzmann superano il limite della rete di
  Hopfield alzando la temperatura, e come si addestrano con la contrastive
  divergence."
---
# Alzare la temperatura: le macchine di Boltzmann

Nella rete di Hopfield la pallina può soltanto scendere. Se l'indizio la posa
sul pendio sbagliato, la pallina finisce nella valle sbagliata (o in un ricordo
fantasma) e da lì non esce più.

C'è poi un limite più profondo: la rete *ricorda*, ma non *inventa*. I suoi
venticinque neuroni coincidono uno a uno con le venticinque caselle del disegno
da ricordare, e non ne resta nessuno libero per annotare qualcosa di proprio,
per esempio che nelle tre lettere le caselle accese sono sempre nove su
venticinque. Di una rete che non ha neuroni liberi per queste annotazioni si
dice che non ha **rappresentazioni interne** (*internal representations*).

Ai due limiti risponde la **macchina di Boltzmann** (*Boltzmann machine*), che
aggiunge alla rete di Hopfield la temperatura e i **neuroni nascosti**. La
temperatura è il parametro della ricottura simulata, presentata
nell’{doc}`apertura sui modelli a energia </ModelliEnergia/overview>`, e
permette alla pallina di risalire; i neuroni nascosti sono i neuroni liberi
per le annotazioni.

I neuroni nascosti si chiamano così perché non compaiono né fra gli ingressi né
fra le uscite, come i neuroni degli strati intermedi di una rete neurale. I
neuroni su cui si presentano i dati si dicono invece **visibili**.

Il nome della macchina compare già nel 1983, in un lavoro di Scott Fahlman,
Geoffrey Hinton e Terrence Sejnowski {cite}`fahlman1983massively`. L'algoritmo
di apprendimento, quello descritto qui, viene invece fissato nel 1985 da un
articolo di David Ackley, Hinton e Sejnowski {cite}`ackley1985learning`.

Il nome rende omaggio a Ludwig Boltzmann, uno dei padri della meccanica
statistica, cioè della parte della fisica che spiega il comportamento di
miliardi di particelle contando le configurazioni possibili invece di seguirle
una per una. Il richiamo alla fisica ha un contenuto preciso: se si lascia
evolvere la rete abbastanza a lungo, con la temperatura sopra zero, e la si
osserva a istanti presi a caso, si scopre che passa più tempo nelle valli
profonde e pochissimo sulle cime. Le proporzioni sono quelle che Boltzmann
aveva calcolato un secolo prima per un gas o per un pezzo di metallo caldo, e
si ottengono con la stessa formula.

[Il tempo che la rete passa in una regione è una probabilità]{.pt-matita}. Se
la rete può arrivare da ogni configurazione a ogni altra (e con la temperatura
sopra zero è così), la frazione di tempo che trascorre in una regione dello
spazio degli stati tende, a lungo andare, alla probabilità $P$ di quella
regione. Ad esempio, se osservando la rete a intervalli regolari un milione di
volte la si trova trentamila volte in fondo a una certa valle, la probabilità
di quella valle è circa il 3%. Poiché la rete passa più tempo dove il paesaggio
è più basso, la probabilità di una configurazione è tanto più alta quanto più
in basso si trova. Per calcolarla, però, serve la funzione di partizione, a cui
è intitolata la sezione {doc}`Oltre la
partizione </ModelliEnergia/oltre-la-partizione>`.

`````{tab} Elementare

La pallina è ferma in una conca che non è la valle giusta, e se il paesaggio
resta immobile non ne uscirà più. Per farla uscire serve una scossa, ed è
questa la temperatura. Scuoti il paesaggio come scuoteresti una scatola da
scarpe con dentro una pallina: con scossoni forti la pallina salta fuori anche
dalle valli profonde e gira dappertutto, con scossoni deboli resta nei
fondovalle. Conviene allora scuotere forte all'inizio e poi sempre più piano:
finché le scosse sono abbastanza forti, la pallina esce dalle conche poco
profonde, e quando torna la calma si ferma in una valle profonda.

I neuroni nascosti sono taccuini interni: caselle in più, che non
corrispondono a nessuna casella del disegno e servono alla rete per annotare
le regolarità che scopre nei disegni («qui c'è una riga verticale», «questi
due angoli vanno insieme»).

Imparare diventa un confronto fra due fasi, la *veglia* e il *sogno*. Nella
veglia la macchina guarda i dati veri e segna quali coppie di caselle si
accendono insieme. Segna soltanto le coppie, perché ogni suo legame collega due
caselle e non sa registrare altro.

Alcune regolarità, però, con i legami a due a due non si possono scrivere. Una
regola come «nella riga in cima le caselle accese sono sempre in numero pari»
riguarda cinque caselle insieme, e la difficoltà si vede già con tre caselle.
I modi di accenderne un numero pari sono quattro: nessuna, la prima e la
seconda, la prima e la terza, la seconda e la terza. Se guardi soltanto la
prima e la seconda casella, in questi quattro disegni le trovi accese insieme
una volta, spente insieme una volta e discordi due volte, come se le avessi
tirate a sorte con due monete; e lo stesso vale per ogni altra coppia. I
legami, che guardano due caselle alla volta, non trovano quindi niente da
segnare.

A questo servono i taccuini. Ogni taccuino ha un legame con ciascuna casella
del disegno, e può imparare ad accendersi quando vede accese almeno un certo
numero di caselle: un taccuino si accende se ne vede accesa almeno una, un
altro se ne vede accese almeno due, e così via. Dai taccuini accesi si legge
quante caselle sono accese, e quindi se sono in numero pari: con i legami
giusti, anche negativi, il paesaggio diventa più basso proprio dove il numero è
pari. In questo modo la macchina impara una regolarità che riguarda molte
caselle insieme, affidandola ai taccuini.

Nel sogno, invece, si lascia che la macchina inventi configurazioni per conto
suo, e si segnano di nuovo le coppie di caselle che si accendono insieme. Poi
si ritoccano i legami. Ritoccare un legame vuol dire deformare il paesaggio,
perché sono i legami a decidere l'altezza di ogni punto. Rinforzare ciò che si
vede da svegli abbassa il terreno sotto i dati veri; indebolire ciò che si vede
soltanto in sogno lo alza sotto le fantasie. Per ogni legame le due cose si
fanno con un solo ritocco, che tiene conto insieme della veglia e del sogno. Si
smette quando i sogni non si distinguono più dalla veglia, cioè quando ciò che
la macchina immagina ha le stesse regolarità di ciò che ha visto.

Il problema è il tempo che tutto questo richiede. Per sognare bene bisogna
scuotere la macchina finché non smettono di cambiare le proporzioni del tempo
che passa in ogni valle, cioè finché mille occhiate in più non spostano più i
conteggi: solo allora questi descrivono il paesaggio intero, e non soltanto il
tratto che la pallina ha percorso fin lì. Quel momento arriva tardissimo.

Nella macchina del 1985 anche la veglia era lentissima, perché ogni taccuino
era collegato, oltre che alle caselle, agli altri taccuini: nessuno poteva
decidere se accendersi finché non sapeva che cosa facevano gli altri. Perfino
con i dati veri davanti, quindi, bisognava aspettare che i taccuini si
mettessero d'accordo, e l'attesa andava ripetuta da capo per ogni singolo dato
dell'archivio.

`````

`````{tab} Superiore

Nella macchina di Boltzmann l'aggiornamento del neurone $i$ diventa
stocastico:

$$
P(s_i = +1) = \sigma\!\left(\frac{2 h_i}{T}\right)
= \frac{1}{1 + e^{-2 h_i / T}},
$$

dove $h_i = \sum_{j \neq i} w_{ij} s_j$ è il campo locale, $\sigma$ la
{doc}`sigmoide </RetiNeurali/funzioni-attivazione>` e $T > 0$ la temperatura.
Il fattore 2 non è un refuso: deriva dalla convenzione $s_i \in \{-1,+1\}$
degli spin, con cui la {doc}`sezione sulla memoria associativa
</ModelliEnergia/memoria-associativa>` ha scritto l'energia, mentre Hopfield,
nel 1982, usava $\{0,1\}$. Per ricavarlo si calcola il rapporto di Gibbs fra i
due stati possibili del neurone. Con gli spin le loro energie valgono
$E(s_i = \pm 1) = \mp h_i + \text{cost}$, e differiscono quindi di
$\Delta E = 2h_i$:

$$
P(s_i = +1) = \frac{e^{h_i/T}}{e^{h_i/T} + e^{-h_i/T}}
= \frac{1}{1 + e^{-2h_i/T}} .
$$

È dunque il salto $2h_i$, e non $h_i$, a produrre il 2. Chi confronta la
formula con altre fonti deve controllare quale convenzione usano. Ad esempio,
l'articolo originale di Ackley, Hinton e Sejnowski usa unità in $\{0,1\}$: lì
il salto è $h_i$ e la formula è $\sigma(h_i/T)$, senza il fattore. È la stessa
forma delle condizionali della macchina ristretta (RBM), su cui opera la
contrastive divergence.

Per $T \to 0$ si ritrova l'aggiornamento deterministico di Hopfield. Per $T$
grande, invece, la rete accetta spesso anche mosse che *alzano* l'energia, e
può così uscire dai minimi locali; abbassare $T$ gradualmente è la *ricottura
simulata*. All'equilibrio termico la rete visita gli stati secondo la
distribuzione di Boltzmann–Gibbs

$$
P(\mathbf{s}) = \frac{e^{-E(\mathbf{s})/T}}{Z},
\qquad
Z = \sum_{\mathbf{s}'} e^{-E(\mathbf{s}')/T},
$$

dove $Z$ (la funzione di partizione) somma su tutti i $2^N$ stati possibili. È
questa somma a fare della rete un vero modello probabilistico, ma il numero dei
suoi termini cresce in modo esponenziale con il numero dei neuroni, e calcolarla
diventa proibitivo.

Anche questo risultato, come quello sulla memoria di Hopfield, dipende da
alcune ipotesi, che qui sono quattro e tutte necessarie. La prima è la
simmetria dei pesi: senza $w_{ij} = w_{ji}$ la dinamica ha in generale una
distribuzione stazionaria diversa da questa, e di solito priva di forma chiusa.
Nella memoria di Hopfield la simmetria garantiva la discesa dell'energia; qui
serve perché la distribuzione stazionaria sia questa. La seconda è
l'aggiornamento asincrono: con l'aggiornamento sincrono, quello di Little, la
distribuzione stazionaria è
un'altra, per la stessa differenza che nella memoria di Hopfield faceva cadere
la garanzia di discesa. Ogni aggiornamento di un neurone, inoltre, è una mossa
del campionamento di Gibbs che lascia invariata questa distribuzione. Se il
neurone da aggiornare si sceglie a caso vale anche il bilancio dettagliato; con
una scansione in ordine fisso (o per permutazioni, come nel codice della
memoria di Hopfield) l'invarianza resta, ma la catena composta non è
reversibile.

La terza ipotesi è una temperatura $T > 0$: a $T = 0$ la catena resta bloccata
nel primo minimo. La quarta è che ogni neurone venga visitato infinitamente
spesso.

I neuroni si dividono in visibili, sui quali si presentano i dati, e nascosti,
variabili latenti che catturano regolarità di ordine superiore.
L'apprendimento massimizza la verosimiglianza dei dati sui visibili, e il
gradiente ha la forma di un contrasto fra due medie:

$$
\Delta w_{ij} \;\propto\; \langle s_i s_j \rangle_{\text{dati}}
- \langle s_i s_j \rangle_{\text{modello}},
$$

dove $\langle \cdot \rangle$ indica il valore atteso. Le parentesi angolari
sono la notazione dei fisici per ciò che altrove si scrive $\mathbb{E}[\cdot]$,
e si mantengono perché la formula compare così nella letteratura.

Il primo termine è la correlazione media fra i neuroni $i$ e $j$ quando i
visibili sono bloccati sui dati: è la **fase positiva** (*positive phase*), la
«veglia». Il secondo è la stessa correlazione quando la rete è libera di
campionare da sé: è la **fase negativa** (*negative phase*), il «sogno». Il
«$\propto$» nasconde un fattore $1/T$, per cui il tasso di apprendimento
effettivo dipende dalla temperatura alla quale si raccolgono le statistiche.

La derivazione è quella che la sezione {doc}`Oltre la partizione
</ModelliEnergia/oltre-la-partizione>` svolge per un'energia qualunque,
applicata due volte. Usa la derivata $\partial E/\partial w_{ij} = -s_i s_j$
(il fattore 2 che cancella il $\tfrac12$ viene dal vincolo di simmetria, che
fa di $w_{ij}$ e $w_{ji}$ un parametro solo). Poiché i dati vincolano soltanto
i visibili, bisogna poi passare alla marginale, cioè sommare la
distribuzione congiunta su tutte le configurazioni dei nascosti: compare così
una seconda media, quella sui nascosti dati i visibili. Da qui nascono i due
termini del gradiente.

Nella macchina di Boltzmann originale, a connettività generale, sono costosi
da stimare tutti e due i termini, e non soltanto il secondo. Anche con i
visibili bloccati sui dati la media $\langle s_i s_j \rangle_{\text{dati}}$
non ha forma chiusa, perché le unità nascoste sono collegate fra loro: va
quindi stimata anch'essa portando una catena all'equilibrio, e per *ogni*
vettore di addestramento.

Nell'esperimento 40-10-40 del loro articolo, Ackley, Hinton e Sejnowski
eseguono per ogni passo di gradiente quaranta ricotture, una con ciascuno dei
quaranta vettori bloccato, e altrettante senza bloccare niente: ottanta
ricotture per un solo aggiornamento dei pesi. La fase positiva costa quanto la
negativa, perché va ripetuta dato per dato. Questo doppio ciclo rende
l'algoritmo originale inutilizzabile oltre i piccoli problemi dimostrativi, e
l'RBM ne elimina una metà.

`````

## Il sogno abbreviato: contrastive divergence

La via d'uscita arriva quasi vent'anni dopo, ancora da Hinton, ed è la
**contrastive divergence** {cite}`hinton2002training`, in italiano
«divergenza contrastiva». Il nome viene dalla funzione obiettivo che Hinton
scrive, una differenza fra due divergenze di Kullback e Leibler. La divergenza
di Kullback e Leibler, presentata nel {doc}`capitolo sulla teoria
dell'informazione </Matematica/teoria-informazione>`, misura quanto una
distribuzione si discosta da un'altra, e l'obiettivo è
$\mathrm{KL}(p_0 \,\|\, p_\theta) - \mathrm{KL}(p_k \,\|\,
p_\theta)$.

Qui $p_\theta$ è la distribuzione del modello, $p_0$ quella dei dati e $p_k$
quella del sogno abbreviato, cioè degli stati che la rete raggiunge quando, a
partire dai dati, la si lascia evolvere per $k$ passi. Nella differenza fra le
due divergenze si ritrova il contrasto fra veglia e sogno. In breve, [si
rinuncia al sogno completo]{.pt-matita}: invece di lasciar sognare la macchina
finché il sogno non si assesta, la si fa partire da un dato vero e le si
concede un solo istante di fantasia.

`````{tab} Elementare

Per risparmiare tempo si può barare in due modi. Il primo è interrompere il
sogno quasi subito: lo si fa cominciare da un dato vero e lo si ferma dopo un
istante di fantasia. Il sogno che ne esce è appena abbozzato, ma dura un attimo
invece di un'eternità, e per ritoccare i legami basta.

Questo primo modo ha però un difetto: partendo sempre da cose vere, la
macchina non va mai a esplorare le regioni in cui sbaglia di molto, e quelle
regioni restano sbagliate, perché nessuno ci va ad alzare il terreno.

Il secondo modo rimedia a questo difetto senza allungare i tempi: invece di far
ricominciare il sogno da capo ogni volta, lascia continuare quello di prima.
Poco alla volta il sogno si allontana dai dati e arriva anche nei posti dove la
macchina si illude. Questo modo si chiama **contrastive divergence
persistente**, e «persistente» è il sogno, che non viene mai interrotto.

La scorciatoia ha anche una conseguenza meno evidente, che riguarda il modo di
capire se la macchina sta imparando. Di solito, quando una macchina impara, c'è
un numero che dice quanto sta sbagliando. Questo
numero non è l'energia: l'energia è l'altezza di una singola risposta,
mentre questo numero riguarda l'intera macchina, e lo si controlla una
volta ogni tanto. Imparare vuol dire farlo calare: finché cala si è sulla
strada giusta, e quando smette di calare si è arrivati.

Nella macchina di Boltzmann quel numero resta fuori portata, perché calcolarlo
vorrebbe dire misurare il paesaggio intero: è il problema di cui si occupa la
sezione {doc}`Oltre la partizione </ModelliEnergia/oltre-la-partizione>`. Lo si
può soltanto stimare, con un calcolo lungo e approssimato che si fa di rado,
per esempio per confrontare due macchine a lavoro finito. I ritocchi del sogno
abbreviato somigliano a quelli che farebbero scendere quel numero, ma non
coincidono con essi; e nel caso più studiato si è dimostrato che non
corrispondono nemmeno alla discesa di alcun altro numero. Nessuno può quindi
garantire che la macchina stia andando verso qualcosa invece di girare in
tondo. In pratica, però, sulle reti di allora il metodo funzionava benissimo.

`````

`````{tab} Superiore

Invece di far evolvere la catena fino all'equilibrio, la contrastive divergence
la fa partire *dai dati* e la ferma dopo un solo passo (o pochi), usando lo
stato raggiunto come surrogato della fase negativa. Il metodo funziona
soprattutto sulle macchine di Boltzmann ristrette (RBM), la variante in cui i
collegamenti esistono soltanto fra lo strato visibile e quello nascosto. Con
unità in $\{0,1\}$, $\mathbf{v} \in \{0,1\}^{n_v}$ e
$\mathbf{h} \in \{0,1\}^{n_h}$ ($T = 1$),

$$
E(\mathbf{v}, \mathbf{h}) = -\mathbf{a}^\top \mathbf{v} - \mathbf{b}^\top \mathbf{h}
- \mathbf{v}^\top \mathbf{W} \mathbf{h},
\qquad
p(\mathbf{v}, \mathbf{h}) = \frac{e^{-E(\mathbf{v}, \mathbf{h})}}{Z},
$$

dove $\mathbf{W} \in \mathbb{R}^{n_v \times n_h}$ è la matrice dei pesi e
$\mathbf{a}$, $\mathbf{b}$ sono le soglie dei due strati. Senza legami
all'interno di uno strato, la condizionale si fattorizza:
$p(h_j = 1 \mid \mathbf{v}) = \sigma\big(b_j + (\mathbf{W}^\top \mathbf{v})_j\big)$
e $p(v_i = 1 \mid \mathbf{h}) = \sigma\big(a_i + (\mathbf{W}\mathbf{h})_i\big)$,
cioè la sigmoide senza fattore 2 delle unità in $\{0,1\}$. Ne segue che la fase
positiva ha forma chiusa, e che ogni strato si campiona in blocco, in
parallelo.

Il gradiente
della log-verosimiglianza rispetto ai pesi è
$\mathbb{E}_{\text{dati}}\big[\mathbf{v}\,\mathbb{E}[\mathbf{h} \mid
\mathbf{v}]^\top\big] -
\mathbb{E}_{p(\mathbf{v}, \mathbf{h})}\big[\mathbf{v}\mathbf{h}^\top\big]$,
e CD-$k$ sostituisce il secondo termine con la catena di Gibbs fermata dopo
$k$ passaggi alternati partendo dal dato $\mathbf{v}^{(0)}$:

$$
\Delta \mathbf{W} = \eta \Big( \mathbf{v}^{(0)} \hat{\mathbf{h}}^{(0)\top}
- \mathbf{v}^{(k)} \hat{\mathbf{h}}^{(k)\top} \Big),
\qquad
\hat{\mathbf{h}}^{(t)} = \sigma\big(\mathbf{b} + \mathbf{W}^\top \mathbf{v}^{(t)}\big).
$$

Per $k \to \infty$ si ritrova il gradiente esatto; a $k$ finito l'aggiornamento
trascura il termine dovuto al fatto che anche $p_k$ dipende dai parametri. Il
costo è $O(k \, n_v n_h)$ per esempio di addestramento. In sintesi, l'RBM porta
in forma chiusa la fase positiva, cioè la metà costosa perché va ripetuta dato
per dato, e la contrastive divergence accorcia l'altra.

Nell'RBM la somma sulle nascoste si svolge un'unità alla volta, e la marginale
delle visibili è $p(\mathbf{v}) = e^{-F(\mathbf{v})}/Z$, con l’*energia libera*

$$
F(\mathbf{v}) = -\mathbf{a}^\top \mathbf{v}
- \sum_{j=1}^{n_h} \log\!\big(1 + e^{\,b_j + (\mathbf{W}^\top \mathbf{v})_j}\big),
$$

che si calcola in $O(n_v n_h)$. Da questa espressione si ricava che anche i
gradienti rispetto alle soglie hanno la stessa forma di contrasto:
$\mathbb{E}_{\text{dati}}[\mathbf{v}] -
\mathbb{E}_{p}[\mathbf{v}]$ per $\mathbf{a}$ e
$\mathbb{E}_{\text{dati}}[\hat{\mathbf{h}}] - \mathbb{E}_{p}[\mathbf{h}]$ per
$\mathbf{b}$.

Resta fuori portata soltanto $Z$, che somma $e^{-F}$ su $2^{n_v}$
configurazioni (o, simmetricamente, su $2^{n_h}$ configurazioni delle
nascoste). Il calcolo esatto richiede $O(2^{\min(n_v, n_h)}\, n_v n_h)$ ed è
praticabile finché il minimo dei due resta sotto una ventina di unità; oltre
questa soglia la funzione di partizione si stima, per esempio con
l’*annealed importance sampling* {cite}`salakhutdinov2008quantitative`. Due
RBM si confrontano con queste stime, perché la log-verosimiglianza, che
la contrastive divergence non segue, si può misurare soltanto passando da $Z$.

L'aggiornamento della contrastive divergence ha due proprietà diverse, che si
confondono con facilità. La prima è che, per costruzione, è una stima
*distorta* del gradiente della log-verosimiglianza: la fase negativa esatta
viene sostituita da una catena fermata dopo un passo, e la sostituzione
introduce una distorsione. La seconda è che non è il gradiente *esatto* di
nessuna funzione. Sutskever e Tieleman danno due dimostrazioni di questo
secondo risultato, che attribuiscono a Tieleman (2007). Le dimostrazioni
valgono per l'aggiornamento CD1 *noiseless* (cioè con le attese calcolate
esattamente, non stimate) su RBM binarie {cite}`sutskever2010convergence`. Il
risultato non va oltre questo caso, e sono gli stessi autori a dirlo: non sono
riusciti a escludere che CD stia comunque minimizzando qualcosa per altra via,
e concludono che dimostrare la convergenza di CD resta un problema aperto.

Si può poi costruire un termine di penalità (artificioso, ma legittimo) con cui
CD cicla all'infinito invece di fermarsi. Con la consueta penalità $L^2$,
invece, gli stessi autori dimostrano che un punto fisso esiste per le macchine
di Boltzmann completamente visibili; per le RBM, come osservano, l'esistenza è
banale.

I due autori delimitano l'enunciato richiamando risultati anteriori di Aapo
Hyvärinen (2007). Se la catena è di Langevin, nel limite di rumore
infinitesimo, lo stesso aggiornamento *diventa* il gradiente dello score
matching, che la sezione {doc}`Oltre la partizione
</ModelliEnergia/oltre-la-partizione>` presenta come seconda via; se invece la
catena campiona una componente scelta a caso dalla sua condizionale,
l'aggiornamento diventa il gradiente della pseudo-verosimiglianza. Proprio nel
caso più comune, il campionamento di Gibbs su RBM binarie, l'aggiornamento non
è il gradiente esatto di niente. In pratica il metodo funzionava lo stesso: per
anni un campo di ricerca ha usato uno strumento attribuendogli una proprietà
che non aveva.

La contrastive divergence ha poi un secondo difetto, più intuitivo: partendo
sempre dai dati, la catena esplora soltanto i loro dintorni, e le
regioni in cui il modello mette per errore molta probabilità restano
inesplorate: nessuna catena le raggiunge, e la loro energia non viene alzata.
Il rimedio più semplice è la **persistent contrastive divergence**
{cite}`tieleman2008training`, nota in statistica già da prima con il nome di
*stochastic maximum likelihood* {cite}`younes1999convergence`. Invece di far
ripartire le catene dai dati a ogni passo, se ne mantiene un insieme fisso, e
ciascuna prosegue da dove era arrivata. Così, nel corso dell'addestramento, il
«sogno» ha il tempo di allontanarsi dai dati e di visitare lo spazio degli
stati. L'idea si ritrova intatta, con un serbatoio di campioni al posto
dell'insieme fisso di catene, nei modelli a energia per le immagini di una
decina d'anni dopo, descritti nei
{doc}`paesaggi di oggi </ModelliEnergia/paesaggi-di-oggi>`.

`````

La macchina che ha avuto più seguito ha meno collegamenti di quella di Ackley,
Hinton e Sejnowski, nella quale ogni neurone è collegato a tutti gli altri: i
collegamenti restano soltanto fra un neurone visibile e uno nascosto, e non ce
ne sono più fra due visibili o fra due nascosti
({numref}`fig-neuroni-nascosti`). Si chiama **macchina di Boltzmann
ristretta**, e la sigla inglese **RBM**, da *restricted Boltzmann machine*, è
quella che si usa ovunque. La propose Paul Smolensky nel 1986, con il nome di
*harmonium* {cite}`smolensky1986information`, sedici anni prima della
contrastive divergence che l'ha resa praticabile.

```{figure} ../figures/neuroni-nascosti.svg
:name: fig-neuroni-nascosti
:alt: "Due schemi affiancati, con le stesse otto caselle: tre in alto in teal, i taccuini interni, cioè i neuroni nascosti, e cinque in basso in terracotta, le caselle dei dati. A sinistra, «macchina di Boltzmann», sono collegate tutte con tutte: i tredici legami dentro un gruppo, in ocra, si aggiungono ai quindici che uniscono i due gruppi. A destra, «macchina di Boltzmann ristretta», i legami in ocra non ci sono più e restano soltanto i quindici fra un gruppo e l'altro, cioè uno schema a due file in cui nessun taccuino tocca un altro taccuino."
:width: 100%

A sinistra la macchina di Boltzmann, in cui ogni casella è collegata a tutte le
altre; a destra la macchina ristretta, in cui restano soltanto i legami fra le
due file e i tredici in ocra spariscono. È questo taglio a permettere che, con
i dati veri davanti, ogni neurone nascosto decida da sé invece di aspettare i
vicini.
```

Togliere quei legami rende immediata la veglia. Se i nascosti non sono
collegati fra loro, con i visibili fissati sui dati ogni nascosto dipende
soltanto dai dati, e nessuno deve aspettare la decisione di un altro: non c'è
un equilibrio da raggiungere, e si calcola tutto in un colpo solo. Alla
lentezza del sogno provvede invece la contrastive divergence, e insieme i due
interventi rendono praticabile ciò che nel 1985 non lo era.

Che ogni nascosto, con i visibili fissati, dipenda soltanto da questi è un caso
particolare di una regola che vale per qualunque struttura dei collegamenti.
Una distribuzione su variabili unite da legami senza verso, che dicono soltanto
che due variabili si influenzano e non quale delle due influenzi l’altra, si
chiama **modello grafico non orientato** (*undirected graphical model*), o
*campo aleatorio di Markov*. La macchina di Boltzmann è un modello di questo
tipo, e il grafo dei suoi collegamenti si legge come un elenco di indipendenze:
dice chi dipende da chi, e quali variabili bisogna conoscere perché la
dipendenza si interrompa {cite}`hastie2009elements`.

`````{tab} Elementare

Il disegno dei legami funziona come un passaparola. Due caselle legate si
influenzano direttamente; due caselle non legate possono influenzarsi soltanto
attraverso altre, lungo una strada di legami. Se però ogni strada dall’una
all’altra passa per caselle di cui si conosce già lo stato, le due non hanno
più niente da dirsi: tutto quello che una potrebbe raccontare dell’altra è già
scritto nelle caselle che stanno in mezzo.

Nella rete ristretta ogni strada fra due taccuini passa per le caselle dei
dati. Quando i dati sono davanti, quindi, i taccuini non si dicono niente, e
per questo ognuno decide da sé; lo stesso vale al contrario per le caselle,
quando sono fissati i taccuini.

Per i taccuini, però, questa indipendenza vale soltanto con i dati davanti.
Senza guardare i dati i taccuini non sono affatto indipendenti: se due
taccuini sono legati alla stessa casella, uno acceso rende più probabile che
quella casella sia accesa, e la casella accesa rende più probabile che si
accenda anche l’altro. Il passaparola si interrompe soltanto quando chi sta in
mezzo è già noto. Quando fra due caselle c’è una strada sola, allungarla non
rende mai il passaparola più forte, e di solito lo rende più debole.

Il disegno dei legami dice anche come è fatto il paesaggio. L’altezza di un
punto si calcola sommando dei pezzi, e ogni pezzo può guardare soltanto
caselle legate tutte fra loro, a due a due.

Prendi tre caselle legate a triangolo. Nella macchina di Boltzmann i pezzi sono
tre, uno per legame: uno guarda la prima e la seconda casella, uno la seconda e
la terza, uno la prima e la terza, e ciascuno abbassa o alza il paesaggio a
seconda dello stato delle sue due caselle. Siccome le tre caselle sono tutte
legate fra loro, il disegno permetterebbe anche un quarto pezzo che le guarda
tutte e tre insieme, per esempio un pezzo che abbassa il paesaggio solo quando
se ne accendono esattamente due. La macchina di Boltzmann non usa pezzi di
questo tipo e si ferma a quelli a due a due. È per questo che, senza
taccuini, la regola del numero pari su cinque caselle non si poteva scrivere.

`````

`````{tab} Superiore

Un grafo non orientato $G = (V, E)$ sulle variabili $\mathbf{s}$ si dice *grafo
di Markov* per $p$ se l’assenza di un arco corrisponde a un’indipendenza
condizionale dato tutto il resto, cioè se $s_i \perp s_j \mid \mathbf{s}_{V
\setminus \{i,j\}}$ per $(i, j) \notin E$ (proprietà di Markov a coppie). Qui
$p$ è minuscola come nella letteratura sui grafi, e con $T = 1$ coincide con la
$P$ di Boltzmann-Gibbs. Per distribuzioni strettamente positive la proprietà a
coppie equivale alla proprietà globale: se $C$ separa $A$ da $B$, cioè se ogni
cammino fra i due insiemi passa per $C$, allora $\mathbf{s}_A \perp
\mathbf{s}_B \mid \mathbf{s}_C$. Per il teorema di Hammersley e Clifford
equivale anche alla fattorizzazione sulle cricche massimali $\mathcal{C}$, cioè
sui sottoinsiemi di nodi tutti adiacenti fra loro che non si possono ampliare
senza perdere questa proprietà:

$$
p(\mathbf{s}) = \frac{1}{Z} \prod_{C \in \mathcal{C}} \psi_C(\mathbf{s}_C)
= \frac{1}{Z} \exp\Big(-\sum_{C \in \mathcal{C}} E_C(\mathbf{s}_C)\Big),
\qquad \psi_C > 0,
$$

cioè un modello a energia con un termine per cricca e la sua funzione di
partizione {cite}`hastie2009elements`.

Il grafo, tuttavia, non fissa l’ordine delle interazioni: su un triangolo
possono stare sia tre potenziali a coppie sia un solo potenziale a tre
variabili. La macchina di Boltzmann adotta la scelta a coppie, la più
parsimoniosa, con un parametro per legame:
$E(\mathbf{s}) = -\sum_{(i,j) \in E} w_{ij}\, s_i s_j$ più le soglie, che sono
termini su una sola variabile. Per questo una dipendenza di ordine più alto fra
le visibili, come la parità, si ottiene soltanto marginalizzando delle
nascoste.

Nell’RBM il grafo è bipartito: $\mathbf{v}$ separa ogni coppia di nascoste, da
cui $p(\mathbf{h} \mid \mathbf{v}) = \prod_j p(h_j \mid \mathbf{v})$, e
simmetricamente per le visibili dato $\mathbf{h}$. La separazione, però, dà
l’indipendenza soltanto condizionando. Marginalizzando
$\mathbf{v} \in \{0,1\}^{n_v}$,

$$
p(\mathbf{h}) \propto e^{\mathbf{b}^{\!\top}\mathbf{h}}
\prod_{i=1}^{n_v} \big(1 + e^{a_i + (\mathbf{W}\mathbf{h})_i}\big),
$$

e ogni fattore dipende da tutte le $h_j$ legate alla visibile $i$: le nascoste
risultano accoppiate attraverso le visibili che condividono.

Il grafo non determina nemmeno quanto la dipendenza si attenui lungo un
cammino. Su un albero, dove il cammino fra due nodi è unico, ogni nodo
intermedio separa i due estremi, e l’informazione mutua non può crescere
allontanandosi: è la disuguaglianza di elaborazione dei dati (*data processing
inequality*). Con cicli e accoppiamenti forti questa garanzia non c’è.

`````

Per verificare queste indipendenze consideriamo una rete ristretta minuscola,
con tre visibili, due nascosti e i legami scelti a mano: il primo visibile è
legato a tutti e due i nascosti, il secondo visibile soltanto al primo
nascosto, il terzo soltanto al secondo. Con così poche variabili la
distribuzione si calcola per intero, $Z$ compresa, e le indipendenze si
misurano invece di supporle. La misura è la correlazione, che vale zero quando
una variabile non dice niente dell’altra, uno quando le due si accendono e si
spengono sempre insieme, ed è negativa quando vanno in senso opposto.

```python
import itertools
import numpy as np

# tre visibili e due nascosti; i legami esistono solo fra visibili e nascosti
W = np.array([[3.0, 3.0],     # il primo visibile è legato ai due nascosti
              [3.0, 0.0],     # il secondo solo al primo
              [0.0, 3.0]])    # il terzo solo al secondo
a, b = np.full(3, -2.0), np.full(2, -2.0)          # le soglie: spenti, da soli

# la distribuzione intera, stato per stato, con la sua Z
P = np.zeros((2,) * 5)
for s in itertools.product([0, 1], repeat=5):
    v, h = np.array(s[:3]), np.array(s[3:])
    P[s] = np.exp(a @ v + b @ h + v @ W @ h)
P /= P.sum()

def correlazione(Q):
    """Correlazione fra le due variabili di una tabella 2 x 2 di probabilità."""
    Q = Q / Q.sum()
    p, q = Q[1, :].sum(), Q[:, 1].sum()
    return (Q[1, 1] - p * q) / np.sqrt(p * (1 - p) * q * (1 - q))

tutte = list(itertools.product([0, 1], repeat=3))
ignorate = lambda assi: correlazione(P.sum(axis=assi))   # sommando via il resto
fissate = max(abs(correlazione(P[v])) for v in tutte)
print(f"i due nascosti, visibili fissati:  {fissate:.3f} nel caso peggiore")
print(f"i due nascosti, visibili ignorati: {ignorate((0, 1, 2)):.3f}")
fissati = max(abs(correlazione(P[:, :, :, i, j].sum(axis=2)))
              for i in (0, 1) for j in (0, 1))
print(f"visibili 1 e 2, nascosti fissati:  {fissati:.3f} nel caso peggiore")
print(f"visibili 1 e 2, nascosti ignorati: {ignorate((2, 3, 4)):.3f}")
print(f"visibili 2 e 3, nascosti ignorati: {ignorate((0, 3, 4)):.3f}")
```

```text
i due nascosti, visibili fissati:  0.000 nel caso peggiore
i due nascosti, visibili ignorati: 0.277
visibili 1 e 2, nascosti fissati:  0.000 nel caso peggiore
visibili 1 e 2, nascosti ignorati: 0.256
visibili 2 e 3, nascosti ignorati: 0.065
```

Con i visibili fissati, la correlazione fra i due nascosti è zero anche nel
caso peggiore, cioè nella combinazione di visibili accesi e spenti in cui si
allontana di più da zero. Lo stesso vale per i visibili 1 e 2 quando sono
fissati i nascosti.

Se invece si ignorano i visibili, sommando su tutti i loro stati, i due
nascosti hanno una correlazione di 0,277, perché sono legati allo stesso
visibile, il primo. Allo stesso modo, ignorando i nascosti, i visibili 1 e 2
hanno una correlazione di 0,256, perché condividono il primo nascosto. I
visibili 2 e 3 non hanno nessun vicino in comune: la strada più corta fra loro
passa per tutti e due i nascosti e per il primo visibile, e la loro
correlazione, 0,065, è più debole ma non nulla.

A metà degli anni Duemila, quando addestrare reti profonde sembrava
impossibile, l’RBM addestrata con la contrastive divergence rimise in moto il
deep learning {cite}`hinton2006fast`. L’idea era di preparare la rete uno
strato alla volta, senza etichette, prima di addestrarla tutta insieme. Questa
preparazione è il pre-addestramento (*pre-training*), e la procedura si
chiamava *greedy layer-wise*, cioè avida e strato per strato. Si addestra una
RBM sui dati e la si congela; i suoi nascosti, accesi o spenti dai dati,
diventano i visibili di una seconda RBM, e così via. Solo alla fine si
rifinisce l’intera rete con le etichette.

Bengio e colleghi mostrarono che lo schema funziona anche sostituendo le RBM
con gli autoencoder, le reti che imparano a ricostruire i propri dati
{cite}`bengio2007greedy`. Erhan e colleghi indagarono sperimentalmente perché
il pre-addestramento funzionasse, e trovarono che serve soprattutto a tenere la
rete lontana dalle soluzioni imparate a memoria, più che ad aiutarla a scendere
più in basso nella funzione di perdita: in altre parole, fa da regolarizzatore
{cite}`erhan2010why`. Nel giro di pochi anni le ReLU, le GPU e archivi di dati
più grandi resero superfluo questo modo di iniziare l’addestramento, e oggi le
RBM non si usano quasi più.

Il modo di ragionare con cui le RBM erano state costruite, invece, è ancora
vivo, e con esso il suo ostacolo principale: la sezione {doc}`Oltre la
partizione </ModelliEnergia/oltre-la-partizione>` mostra quanto costi misurare
il paesaggio intero, cioè calcolare la funzione di partizione.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La macchina di Boltzmann aggiunge alla rete di Hopfield due cose: la
  possibilità di risalire ogni tanto (si scuote il paesaggio, e la scossa si
  chiama temperatura) e alcuni neuroni in più, che non corrispondono a nessuna
  casella del disegno e servono ad annotare le regolarità dei dati.
- Si scuote forte all'inizio e poi sempre più piano: così la pallina esce dalle
  conche poco profonde finché le scosse sono abbastanza forti, e si ferma in
  una valle profonda quando torna la calma. È la *ricottura simulata* nominata
  in apertura di capitolo.
- Imparare è un confronto fra veglia e sogno: si guarda che cosa succede nella
  rete quando le si mostrano i dati veri, poi che cosa succede quando la si
  lascia fantasticare da sola, e si ritoccano i legami per rinforzare ciò che
  si vede nella veglia e indebolire ciò che si vede nel sogno. Si smette quando
  i sogni non si distinguono più dalla veglia.
- Il problema è il tempo, perché sono lenti tutti e due i passaggi: la veglia
  va rifatta da capo con ogni dato, e un sogno fatto per bene non finisce mai.
  La rete ristretta (in sigla RBM: i taccuini interni scollegati fra loro)
  risolve il problema della veglia; la contrastive divergence bara sul sogno,
  concedendo alla macchina un solo istante di fantasia a partire da una cosa
  vera. Il metodo funziona, ma è soltanto una scorciatoia: il numero che dice
  quanto la macchina sta sbagliando rimane fuori portata, e nel caso più
  studiato si è dimostrato che i ritocchi della contrastive divergence non
  sono la discesa di nessun numero.
- Il disegno dei legami dice chi dipende da chi: due caselle non legate si
  influenzano soltanto attraverso quelle che stanno in mezzo, e se queste sono
  note non si dicono più niente. Con i dati davanti i taccuini decidono ognuno
  per conto suo; senza guardare i dati, invece, due taccuini legati alla
  stessa casella si influenzano a vicenda (con legami positivi come quelli
  dell'esempio, vanno d'accordo).
- L'altezza del paesaggio diventa una percentuale soltanto se si misura il
  paesaggio intero, valle per valle: è la funzione di partizione, a cui è
  intitolata la sezione {doc}`Oltre la partizione
  </ModelliEnergia/oltre-la-partizione>`.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La macchina di Boltzmann {cite}`ackley1985learning` aggiunge alla rete di
  Hopfield la temperatura (aggiornamenti stocastici, quindi la possibilità di
  risalire e di uscire dai minimi sbagliati) e i neuroni nascosti
  (rappresentazioni interne, non soltanto pixel).
- All'equilibrio la rete campiona dalla distribuzione di Boltzmann–Gibbs
  $P(\mathbf{s}) = e^{-E(\mathbf{s})/T}/Z$: a partire da questo modello
  l'energia definisce una probabilità, e con essa compare la funzione di
  partizione $Z$.
- L'apprendimento è un contrasto fra la fase positiva (dati) e la fase
  negativa (campioni del modello). Nella macchina originale entrambe
  richiedono una catena portata all'equilibrio, e la positiva va ripetuta per
  ogni dato. L'RBM porta la prima in forma chiusa, e il collo di bottiglia
  resta la seconda.
- La contrastive divergence {cite}`hinton2002training` accorcia la catena a
  uno o pochi passi partendo dai dati; la persistent CD
  {cite}`tieleman2008training` la fa proseguire da un aggiornamento
  all'altro. L'aggiornamento è una stima distorta del gradiente della
  log-verosimiglianza, e nel caso CD1 *noiseless* su RBM binarie non è il
  gradiente esatto di nessuna funzione {cite}`sutskever2010convergence`; se
  stia minimizzando qualcosa per altra via resta un problema aperto. RBM e CD
  hanno avuto un ruolo storico nel far ripartire il deep learning, e oggi non
  si usano quasi più; il linguaggio dell'energia, invece, è ancora in uso.
- La macchina di Boltzmann è un campo aleatorio di Markov a potenziali di
  coppia. La separazione nel grafo dà l'indipendenza condizionale (proprietà
  globale), che per distribuzioni positive equivale alla proprietà a coppie e
  alla fattorizzazione sulle cricche (teorema di Hammersley e Clifford).
  Nell'RBM $p(\mathbf{h} \mid \mathbf{v})$ si fattorizza, mentre
  $p(\mathbf{h})$ non si fattorizza.
```
`````
