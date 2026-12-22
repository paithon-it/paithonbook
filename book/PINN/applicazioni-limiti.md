---
titolo_ricerca: "PINN: applicazioni e limiti delle reti con la fisica"
descrizione: "Dove le reti informate dalla fisica portano un vantaggio reale,
  come nel problema inverso, quali sono i loro limiti e che cosa sono gli
  operatori neurali."
---
# Dove la fisica aiuta e dove no

Un neurochirurgo studia un aneurisma, cioè una sacca che si è gonfiata sulla
parete di un'arteria del cervello e che, se cede, spesso uccide. Al medico
interessa soprattutto quanto preme il sangue contro quella parete, perché la
pressione è fra i fattori che decidono se e quando la sacca si romperà. Per
misurare la pressione dentro un vaso, però, bisogna introdurvi un tubicino, il
catetere: è una manovra invasiva e rischiosa, che su un'arteria malata
raramente si può proporre.

Ciò che si può ottenere, invece, è un filmato. Nel sangue si inietta una
sostanza che gli apparecchi per immagini riescono a vedere, detta
**tracciante**, e la si segue con la risonanza magnetica, che acquisisce
un'immagine dopo l'altra. Il risultato è un filmato che mostra, punto per punto
e istante per istante, quanto tracciante è presente, e nient'altro: si vede
dove si trova la macchia, ma non quanto velocemente scorre il sangue, né quanto
preme. (Esiste anche una risonanza, detta a contrasto di fase, che misura la
velocità del sangue, ma in vasi così piccoli lo fa con poco dettaglio, e
nemmeno quella misura la pressione.) Il problema è lo stesso della molla chiusa
nella scatola, trasferito dentro un'arteria: misurare ciò che è misurabile e
ricavare il resto dalla legge fisica.

Nel 2020 Maziar Raissi, Alireza Yazdani e George Karniadakis pubblicano su
*Science* un metodo, *Hidden Fluid Mechanics*, che ricostruisce velocità e
pressione partendo soltanto dalle immagini del tracciante
{cite}`raissi2020hidden`. Alla rete si forniscono le immagini, che
nell'articolo sono simulate al computer e mostrano soltanto il tracciante; di
pressione non le arriva nessuna misura. Le si impone poi di rispettare tre
leggi: l'equazione che descrive come il tracciante viene trasportato dal flusso
e si diffonde, le equazioni di Navier–Stokes, che descrivono il moto di un
fluido, e l'incomprimibilità. Per essere coerente sia con quelle leggi sia con
il filmato, la rete è costretta a ricostruire anche i **campi** che nel filmato
non compaiono, cioè le grandezze che hanno un valore in ogni punto dello spazio
e in ogni istante: la velocità del sangue e, soprattutto, la sua pressione.

`````{tab} Elementare

Il risultato sembra un gioco di prestigio, ma smette di sembrarlo appena si
guarda che cosa dicono quelle leggi, che formano una catena di due anelli.

Il primo anello lega il filmato alla velocità. Il tracciante non si muove da
solo: va dove lo porta il sangue, come una macchia di colore versata in un
fiume. Per questo il modo in cui la macchia si allunga e si sposta dice molto
della corrente che l'ha trascinata. Non dice tutto, però: dove il colore è
uniforme, una corrente vale l'altra, perché spostare acqua colorata in mezzo ad
acqua dello stesso colore non lascia traccia. Nel filmato, quindi, la velocità
non si vede, ma dove la macchia ha dei bordi il filmato restringe moltissimo i
valori che la velocità può avere.

Il secondo anello lega la velocità alla pressione, ed esprime un fatto che
tutti conosciamo anche senza saperlo nominare: un fluido viene spinto verso i
punti in cui la pressione è più bassa. Se lasci andare l'imboccatura di un
palloncino gonfio, l'aria schizza fuori, perché dentro la pressione è alta e
fuori è più bassa; e più è ripido quel dislivello, più forte è la spinta.

La stessa legge si può leggere anche al contrario. Chi conosce la velocità in
ogni punto e in ogni istante sa anche come sta cambiando, cioè quanto il sangue
accelera, così come per la molla dalla curva si ricavavano pendenza e
curvatura. Se il sangue accelera, qualcosa lo sta spingendo, e a spingerlo è
soprattutto il dislivello di pressione, che deve vincere anche l'attrito
interno del sangue. Una volta noti l'accelerazione e l'attrito, che si ricavano
entrambi dalla velocità, il dislivello non è più libero: lo ha già stabilito la
legge.

Resta un'ultima proprietà. Il sangue, come l'acqua, è **incomprimibile**: per
quanto lo schiacci, il suo volume non cambia. In un fluido incomprimibile la
pressione non compare mai da sola nelle leggi, ma sempre come dislivello fra un
punto e quello vicino. Si ricava quindi di quanto la pressione cambia da un
punto all'altro, non il suo livello: la ricostruzione può dire «qui la pressione
è più alta di cinque millimetri di mercurio che là», ma non se qui vale 105 o
205. Per fissare il livello servirebbe una misura vera, presa in un punto
     qualsiasi, e dentro l'arteria malata è proprio la misura che raramente si
     può prendere.

`````

`````{tab} Superiore

In ogni punto $(\mathbf{x}, t)$ la rete restituisce la concentrazione $c$, la
velocità $\mathbf{u}$ e la pressione $p$, ma delle tre grandezze si osserva
soltanto $c$. La loss somma lo scarto sulle osservazioni e i residui delle tre
equazioni, scritte in forma adimensionale come nell'articolo, con il numero di
Péclet $\mathrm{Pe}$ e il numero di Reynolds $\mathrm{Re}$ noti:

$$
\partial_t c + \mathbf{u}\cdot\nabla c = \mathrm{Pe}^{-1}\,\Delta c,
\qquad
\partial_t \mathbf{u} + (\mathbf{u}\cdot\nabla)\mathbf{u}
= -\nabla p + \mathrm{Re}^{-1}\,\Delta\mathbf{u},
\qquad
\nabla\cdot\mathbf{u} = 0 .
$$

La prima equazione lega il tracciante alla velocità, la seconda lega la
velocità alla pressione, la terza esprime l'incomprimibilità. Il tracciante
vincola $\mathbf{u}$ soltanto attraverso il termine $\mathbf{u}\cdot\nabla c$,
e quindi non dice nulla della velocità dove $\nabla c = \mathbf{0}$, né della
sua componente tangente alle superfici su cui $c$ è costante. Gli autori
avvertono che, senza condizioni al contorno, l'unicità del campo di velocità
non è garantita, e scelgono domini di addestramento in cui il gradiente di
concentrazione normale al bordo è sufficiente. La pressione compare soltanto
attraverso $\nabla p$, e in un fluido incomprimibile svolge il ruolo di
moltiplicatore di Lagrange del vincolo $\nabla\cdot\mathbf{u} = 0$. Ne segue
che due pressioni che differiscono per una costante producono la stessa loss, e
la ricostruzione identifica la pressione soltanto a meno di una costante
additiva.

`````

Le differenze di pressione, comunque, si ricostruiscono, e già da sole dicono
moltissimo: insieme al modo in cui il sangue scorre rasente alla parete,
indicano dove la parete è sollecitata di più. Su una simulazione di aneurisma
intracranico il metodo ricostruisce la pressione senza aver mai ricevuto una
misura di pressione.

Il flusso dell'esperimento era simulato al computer. È questo che permette di
verificare il risultato, ed è anche il suo punto debole, come indicano gli
autori stessi fra i limiti del loro lavoro. Soltanto con dati generati al
computer, infatti, la risposta vera è nota e si può controllare se la
ricostruzione è corretta; quei dati, però, sono più puliti di qualunque
risonanza reale.

[Ricavare ciò che non si può misurare da ciò che si misura è la vera ragione per
studiare le PINN]{.pt-matita}, molto più che rifare il lavoro dei solutori
classici, che lo svolgono già benissimo avanzando a piccoli passi su una
griglia fitta, come nell'apertura del capitolo.

## Il problema inverso

Abbiamo già incontrato sia il problema diretto sia quello inverso: il caffè,
la cui curva si ricostruisce da una legge nota, e la rigidezza della molla,
ricavata da venticinque misure. Resta da capire perché il problema inverso, che
sembra la stessa strada percorsa al contrario, sia tanto più difficile, e
perché il risultato sull'aneurisma abbia un valore particolare.

`````{tab} Elementare

Dalla ricetta alla torta si arriva senza sorprese: chi conosce le dosi, il
forno e i minuti di cottura sa dire, prima di aprire lo sportello, quanto la
torta sarà gonfia e quanto sarà dorata. Nel verso opposto, invece, le sorprese
ci sono. Chi assaggia una torta e prova a indovinarne le dosi ha in mano una
fetta sola, magari con il bordo un po’ bruciato, e molte ricette diverse
producono torte che al palato si somigliano: la risposta può non essere una
sola. E basta un piccolo errore nell'assaggio perché la dose che se ne
ricava sia molto sbagliata: se non ti accorgi di un pizzico di sale, puoi
convincerti che il lievito fosse il doppio.

Eppure la domanda all'indietro è quasi sempre quella che interessa di più,
come la pressione sulla parete ricavata dal filmato del tracciante. La PINN
affronta il problema inverso con naturalezza: [la dose ignota diventa un numero
in più, che l'addestramento regola insieme ai pesi]{.pt-matita} finché la
fisica e le osservazioni non vanno d'accordo.

Risalire alle dosi da un assaggio, del resto, non è un'invenzione delle reti
neurali: al computer lo si fa da decenni con altri metodi, spesso con meno
calcoli. Il pregio della PINN è che il modo di procedere resta lo stesso,
qualunque sia l'assaggio che si ha in mano.

`````

`````{tab} Superiore

Nel **problema diretto** l'equazione e i suoi dati al contorno sono noti, e si
cerca la soluzione $u$. Un problema di questo tipo è di norma *ben posto* nel
senso di Hadamard: la soluzione esiste, è unica e dipende con continuità dai
dati. Nel **problema inverso**, invece, una parte della soluzione è osservata,
spesso in pochi punti e con rumore, e l'incognita è un elemento dell'equazione
stessa: un coefficiente, un termine sorgente, una condizione al contorno.
Questi problemi sono notoriamente *mal posti*: l'unicità può venire meno, e
piccole perturbazioni dei dati possono produrre perturbazioni enormi della
stima.

La PINN affronta i due casi con la stessa formulazione. Nel problema diretto
minimizza $\mathcal{L}(\theta)$ rispetto ai soli parametri della rete $\theta$;
nel problema inverso tratta il parametro fisico ignoto, che indichiamo con
$\alpha$, come una variabile addestrabile, e minimizza *congiuntamente*

$$
\hat{\theta}, \hat{\alpha} = \arg\min_{\theta,\,\alpha}\ \mathcal{L}(\theta,\alpha),
$$

dove il residuo fisico contenuto in $\mathcal{L}$ dipende ora anche da
$\alpha$. Il gradiente rispetto a questo parametro arriva dalla stessa passata
di backpropagation che calcola quello rispetto ai pesi, e quindi soluzione e
parametro si stimano nello stesso ciclo di discesa.

Una semplificazione retorica diffusa descrive i metodi classici come procedure
per tentativi: si prova un valore, si risolve l'intero problema, si confronta
con i dati e si riprova. Da mezzo secolo non serve più procedere così. Il
metodo dello stato aggiunto ottiene il gradiente della funzione di scarto
rispetto a tutti i parametri incogniti con una risoluzione del problema diretto
e una del problema aggiunto, che costa altrettanto, e questo costo non dipende
dal numero dei parametri. Il gradiente così ottenuto si usa poi in un metodo
quasi-Newton {cite}`plessix2006adjoint`. Anche lì, quindi, c'è un solo problema
di ottimizzazione, e non un ciclo annidato.

La differenza vera è che lo stato aggiunto richiede di derivare e scrivere, per
quella specifica equazione, sia il solutore diretto sia quello aggiunto, mentre
la PINN formula un unico problema non vincolato in $(\theta, \alpha)$ e
incorpora misure sparse, rumorose e di natura eterogenea senza cambiare
formulazione. [È un vantaggio di uniformità e di costo di implementazione, non
di complessità algoritmica]{.pt-matita}.

Il vantaggio non dipende nemmeno dalla *rete*. La stessa formulazione, cioè
il residuo discreto e i dati minimizzati insieme al parametro incognito, si può
applicare a un campo discretizzato su griglia anziché a una rete neurale. È
quanto fanno Karnakov, Litvinov e Koumoutsakos con ODIL, che su problemi di
riferimento misurano un costo computazionale da due a cinque ordini di
grandezza inferiore a quello delle PINN: due o tre nell'inferenza di una
conducibilità, che è il caso inverso, e cinque su un problema a valori iniziali
risolto con il metodo di Newton, il tutto su un solo core di CPU
{cite}`karnakov2024discrete`. Il problema inverso resta il terreno più
favorevole alle PINN, che però anche lì hanno dei rivali.

`````

Nel codice il problema inverso si scrive come nella {doc}`legge dentro la loss
</PINN/come-funziona>`, qualunque sia il parametro fisico che manca. Là era la
rigidezza di una molla; qui prendiamo la diffusività di un materiale, cioè la
rapidità con cui il calore si propaga al suo interno. In tutti e due i casi quel
numero diventa un parametro come i pesi della rete, e si aggiunge all'elenco
dei parametri che l'addestramento aggiorna.

```{code-block} python
:class: pt-non-eseguibile

# Il parametro fisico ignoto (qui la diffusivita', cioe' quanto in fretta
# il calore si propaga nel materiale) diventa un parametro addestrabile,
# indistinguibile da un peso qualsiasi della rete. `rete` e' la candidata
# soluzione u(x, t); u_t e u_xx sono le sue derivate nei punti di collocazione.
alpha = torch.nn.Parameter(torch.tensor(0.5))          # valore iniziale di comodo
ottimizzatore = torch.optim.Adam(                      # ottimizzato insieme ai pesi
    list(rete.parameters()) + [alpha], lr=1e-3
)

# Stare nella lista non basta: alpha si muove solo se compare nel conto da
# cui il gradiente parte, cioe' dentro il residuo.
residuo = u_t - alpha * u_xx
```

## Le applicazioni: dove le PINN portano un vantaggio reale

Oltre all'aneurisma, questa linea di ricerca ha prodotto altre applicazioni
concrete. Fra queste, i casi in cui le PINN portano un vantaggio reale vanno
distinti da quelli in cui sono ancora una promessa da verificare.

**Fluidodinamica ed emodinamica.** Studiano il moto dei fluidi in generale e
del sangue in particolare, e sono il campo di applicazione principale, quello
di *Hidden Fluid Mechanics*: si ricostruiscono velocità e pressione punto per
punto a partire dalle immagini di un tracciante, imponendo le equazioni di
Navier–Stokes come penalità {cite}`raissi2020hidden`. Nel lavoro che ha fondato
il filone, però, le immagini sono simulate e pulite. Il vantaggio delle PINN
non sta nella velocità di calcolo, perché un solutore maturo è più rapido, ma
nella capacità di tenere conto di molte misure reali tutte insieme, operazione
che in gergo si chiama *assimilazione*, e di ricavarne ciò che quelle misure
non contengono.

**Identificazione di parametri nei materiali.** A partire da poche misure di
deformazione o di temperatura si stimano grandezze nascoste, trattandole come
incognite dell'equazione: quanto un materiale resiste alla deformazione sotto
carico (il modulo elastico), quanto si lascia attraversare dal calore (la
conducibilità), quanto si lascia attraversare da un fluido (la permeabilità).
Il metodo funziona quando il modello fisico è quello giusto. Se invece
l'equazione imposta è sbagliata, anche la stima è sbagliata, ma può sembrare
giusta e coerente con tutto il resto: l'unico segnale, quando c'è, è uno scarto
dalle misure che l'addestramento non riesce a eliminare.

**Geofisica e sismica.** Risalire alla struttura del sottosuolo a partire dai
sismogrammi, cioè dai tracciati che i sismografi registrano in superficie, è un
problema inverso da manuale, e lo si è affrontato anche con le PINN. Resta però
un campo di ricerca attivo più che una tecnologia consolidata, perché per lo
stesso problema esistono già metodi classici, maturi e difficili da battere,
noti in inglese come *full-waveform inversion*: simulano le onde in un modello
del sottosuolo e correggono il modello finché i sismogrammi calcolati non
coincidono con quelli registrati.

**Clima e meteo.** [I grandi modelli meteorologici neurali che negli ultimi anni
hanno fatto notizia non sono PINN]{.pt-matita}. GraphCast, una {doc}`rete a
grafo </GraphNeuralNetwork/architetture-applicazioni>`, prevede il tempo dei
dieci giorni successivi su tutto il pianeta in meno di un minuto
{cite}`lam2023graphcast`, e FourCastNet quello di una settimana in meno di due
secondi {cite}`pathak2022fourcastnet`; nella loss
di nessuno dei due, però, compare un'equazione. Entrambi hanno imparato a
prevedere esaminando decenni di mappe meteorologiche del passato. Esistono
anche modelli ibridi, che affiancano componenti apprese a un solutore della
dinamica dell'atmosfera {cite}`kochkov2024neural`.

Le mappe su cui questi modelli imparano non sono l'archivio grezzo delle
misure, che è pieno di lacune e cambia strumenti ogni pochi anni. Sono il
risultato di un lungo lavoro dei centri meteorologici, che riuniscono tutte le
osservazioni disponibili e le rendono omogenee, in modo che ogni punto del
pianeta abbia un valore per ogni ora. Sono i cosiddetti dati di *rianalisi*,
nei quali le osservazioni sono combinate con un modello fisico dell'atmosfera,
che riempie le lacune. I modelli neurali imparano quindi la dinamica dai dati,
e la fisica vi entra attraverso quei dati, non attraverso la loss. Torneremo su
questi modelli fra qualche pagina, in fondo a questa stessa sezione, perché
aprono la strada all'idea più interessante di tutte.

## I limiti, detti con franchezza

Fermarsi alle applicazioni sarebbe disonesto, perché le PINN hanno modi di
fallire ben documentati, e conoscerli fa parte del lavoro di chi le usa. Lo
studio di riferimento è quello di Aditi Krishnapriyan e colleghi, che mostra un
fatto scomodo: una PINN può fallire anche su equazioni semplici
{cite}`krishnapriyan2021characterizing`. La causa non è che la rete sia troppo
povera per rappresentare la soluzione: la curva giusta esiste ed è alla portata
della rete. Il difetto è più subdolo: il percorso per raggiungerla, quello che
l'addestramento compie abbassando la loss un passo alla volta, diventa quasi
impraticabile.

Il primo motivo di fallimento è lo squilibrio fra i termini della loss, che
spingono la rete in direzioni diverse.

`````{tab} Elementare

La loss della PINN ha almeno due termini, e per un'equazione la cui soluzione
dipende dallo spazio e dal tempo ne ha tre o quattro: la fisica, il punto di
partenza, i bordi e, quando ci sono, le misure. Insieme formano un tiro alla
fune: da una parte della corda tira la fisica, dall'altra tutto ciò che si sa
già. Ogni termine ha poi una manopola, che decide quanto è forte la sua
squadra: è quel 100 che, nell'esempio della molla, moltiplicava il termine del
punto di partenza.

Se la giri troppo da una parte vince la fisica, e la rete produce una curva
liscia che però ignora le misure; se la giri troppo dall'altra, la rete segue
fedelmente le misure, anche quelle sporche, e trascura la legge. La soluzione
buona sta nel punto in cui le due forze si bilanciano, ma nessuna formula dà il
valore giusto della manopola: si procede per tentativi, oppure si lascia
che sia l'addestramento a ristimarlo, osservando quanto strattona ciascuna
squadra o quanto in fretta ciascuna avanza. Sulla molla abbiamo proceduto per
tentativi, e su dieci ripartenze la manopola su 1 e quella su 100 hanno
sbagliato strada lo stesso numero di volte, cinque; lo si è potuto sapere
soltanto perché lì la risposta giusta era nota.

Quella manopola, però, non si può far regolare all'addestramento come la
rigidezza della molla nel problema inverso, cioè come un numero in più da
ottimizzare. L'addestramento sposta ogni suo numero nel verso che abbassa il
punteggio, e per la manopola il verso più rapido è portarla a zero: zittire una
delle due squadre fa scendere subito il totale, senza risolvere niente. Chi
riceve il punteggio, insomma, non può decidere anche come viene calcolato. La
manopola si può invece affidare a un arbitro che lavora contro la rete: a ogni
giro l'arbitro aumenta il peso dei punti in cui la rete sbaglia di più, mentre
la rete cerca di sbagliare di meno. L'arbitro spinge il punteggio verso l'alto,
la rete verso il basso, e i due si fermano quando nessun punto resta trascurato.

Nelle formule della letteratura quella manopola si indica con la lettera greca
«lambda», e si trova davanti all'una o all'altra squadra: ciò che conta è il
rapporto fra le due forze.

C'è poi un problema che nessuna posizione della manopola risolve. La squadra
della fisica guarda quanto si piega la curva più che dove passa, e una curva si
piega tanto più quanto più in fretta cambia direzione, indipendentemente dalla
sua altezza: un'increspatura minuscola, se è stretta, si piega moltissimo.
Basta quindi un ritocco invisibile perché quella squadra strattoni con una
forza del tutto diversa, e con una squadra così sensibile nessuna lunghezza del
passo va bene: si avanza al rallentatore, oppure non si avanza affatto. Un
rimedio che funziona è partire da una versione mite della legge e irrigidirla
poco alla volta. Per una sostanza trascinata da una corrente, ad esempio, si
parte da una corrente lenta, che la rete impara senza fatica, e si aumenta la
velocità a piccoli passi, mentre la curva si assesta.

`````

`````{tab} Superiore

La loss composita $\mathcal{L}(\theta) = \mathcal{L}_{\text{fisica}} + \sum_i
\lambda_i\,\mathcal{L}_i$, dove l'indice $i$ scorre sui termini di dati
(misure, condizioni iniziali, condizioni al contorno), definisce un problema di
ottimizzazione multi-obiettivo che si presenta come un problema a obiettivo
singolo. I gradienti dei diversi termini possono puntare in direzioni discordi,
e in quel caso minimizzarne uno peggiora l'altro: i coefficienti $\lambda_i$
stabiliscono il compromesso. La posizione del coefficiente è una convenzione
(nella loss dell'apertura del capitolo moltiplicava la fisica, in quella della
molla le sole condizioni iniziali), e ciò che conta è il rapporto fra i
termini. Per i $\lambda_i$ non esiste una formula chiusa: o li si cerca per
tentativi, o li si ristima durante l'addestramento a partire dalle statistiche
dei gradienti, come propongono Wang, Teng e Perdikaris
{cite}`wang2021understanding`. A ogni passo gli autori calcolano, per ciascun
termine di dati $\mathcal{L}_i$,

$$
\hat{\lambda}_i = \frac{\max_\theta \big|\nabla_\theta
\mathcal{L}_{\text{fisica}}\big|}{\overline{\big|\nabla_\theta
\mathcal{L}_i\big|}}, \qquad \lambda_i \leftarrow (1-\rho)\,\lambda_i +
\rho\,\hat{\lambda}_i,
$$

dove il massimo e la media (indicata dalla barra) sono calcolati sulle
componenti del gradiente rispetto ai pesi, e $\rho = 0{,}9$ è il valore
consigliato nell'articolo (dove il coefficiente si chiama $\alpha$, lettera che
qui indica il parametro fisico ignoto; nel codice pubblicato dagli autori i due
pesi sono invece scambiati, cioè $\rho = 0{,}1$, e i $\lambda_i$ cambiano più
lentamente). In questo modo i termini di dati, che sono quelli da amplificare,
vengono portati alla scala del termine di fisica. Il metodo costa una passata
backward in più per ogni termine.

Un'altra strada, proposta dallo stesso gruppo, assegna a ogni termine, fisica
compresa, un peso inversamente proporzionale alla traccia del blocco
corrispondente del nucleo tangente neurale (*neural tangent kernel*),
$\lambda_i = \mathrm{Tr}(\mathbf{K}) / \mathrm{Tr}(\mathbf{K}_{ii})$
{cite}`wang2022when`. La matrice $\mathbf{K}$ ha elementi
$K_{ab} = \langle \nabla_\theta f_a, \nabla_\theta f_b \rangle$, dove le $f_a$
sono gli scarti nei singoli punti di tutti i termini, di bordo e interni, e
$\mathbf{K}_{ii}$ è il blocco dei punti del termine $i$. Nel regime di rete
larga gli scarti evolvono sotto il flusso del gradiente secondo
$\dot{\mathbf{f}} = -\mathbf{K}\,\mathbf{f}$, e la media degli autovalori del
blocco, $\mathrm{Tr}(\mathbf{K}_{ii})/n_i$, è la velocità media con cui
converge il termine $i$. Il peso serve a riequilibrare queste velocità.

Una terza strada, quella delle *self-adaptive PINN* {cite}`mcclenny2023self`,
assegna un peso a ogni singolo punto e lo addestra in *salita*. Ne risulta un
problema di punto di sella, in cui la rete minimizza e i pesi massimizzano,
così che i punti in cui il residuo resta alto contano sempre di più.

Un ulteriore ostacolo viene dal termine di fisica, che contiene operatori
differenziali di ordine alto (derivate seconde, a volte quarte): questi
rendono il problema mal condizionato, nel senso preciso dei {doc}`richiami di
analisi numerica </Matematica/analisi-numerica>`, e la discesa rallenta o si
blocca. De Ryck e colleghi individuano la causa non nell'ottimizzatore ma in un
operatore preciso, che combina il **quadrato hermitiano** dell'operatore della
PDE con il nucleo tangente del modello: se quell'operatore è mal condizionato,
l'addestramento è lento o impraticabile {cite}`deryck2024operator`. Nel regime
in cui la rete si comporta come un modello lineare, l'operatore ha lo stesso
numero di condizionamento dell'hessiana della loss, e da questa osservazione
gli autori ricavano il precondizionamento che propongono.

Krishnapriyan e colleghi osservano lo stesso fenomeno da un altro punto di
vista, e ne indicano la causa nella regolarizzazione soft, cioè nel fatto di
imporre la PDE come penalità anziché come vincolo esatto: mostrano che è questa
scelta a deformare il paesaggio della loss, e che fra le sue conseguenze c'è un
problema peggio condizionato {cite}`krishnapriyan2021characterizing`. Gli
autori propongono due rimedi, che riducono l'errore anche di uno o due ordini
di grandezza: la *curriculum regularization*, che parte da una versione
addolcita dell'equazione e la irrigidisce gradualmente, e una decomposizione
sequenziale nel tempo.

`````

Il secondo motivo di fallimento riguarda la velocità con cui una rete densa
impara le diverse componenti della soluzione. Impara in fretta quelle a bassa
frequenza, cioè gli andamenti larghi e lenti, e molto più lentamente quelle ad
**alta frequenza**, che cambiano molte volte su una distanza breve (nei suoni,
ad esempio, un'alta frequenza corrisponde a un suono acuto). Il fenomeno si
chiama *spectral bias*.

`````{tab} Elementare

Una rete lavora come un pittore che stende prima, e in fretta, le grandi
campiture di colore, il cielo e il prato, e aggiunge soltanto alla fine, con
enorme lentezza, i dettagli minuti, come le foglie e i riflessi. Per molti
problemi questo va benissimo, ma certe soluzioni fisiche *sono* ricche di
increspature rapide: l'aria attorno all'ala di un aereo, che aderisce alla
superficie e a pochi centimetri di distanza scorre già velocissima; l'acqua di
un fiume in piena, ricca di piccoli vortici; il fronte che avanza fra due masse
d'aria, dove la temperatura cambia in cento chilometri quanto altrove in mille.
In questi casi la rete procede a fatica nei punti in cui dovrebbe essere
precisa, e le mancano i dettagli che contano.

Su un bordo netto, come tagliato col coltello, succede qualcosa di peggio. Il
voto che dice al pittore se rispetta la regola si dà guardando di quanto cambia
il colore da un punto a quello accanto; su un taglio netto, però, il colore
salta di colpo, quel «di quanto cambia» non ha un valore, e il voto non
significa niente. Qui la lentezza non c'entra più: serve un voto di un altro
tipo, che invece di esaminare ogni singolo punto guardi una macchia intera a
cavallo del bordo, cioè quanto colore c'è da una parte e quanto dall'altra.
Questa domanda ha una risposta anche quando il bordo è netto.

C'è infine un terzo problema, diverso dagli altri due: il quadro lunghissimo,
una giornata intera dipinta su una parete, con l'alba a sinistra e la notte a
destra, così che camminare lungo la parete è come veder passare le ore.
Nessuno obbliga il pittore a partire da sinistra e a procedere in ordine:
ritocca un pezzo qua e uno là, e ogni tratto, guardato da vicino, è in regola,
ma l'alba che gli era stata data non arriva mai fino in fondo alla parete. Ne
risulta una giornata piatta e senza ore, che supera tutti i controlli fatti da
vicino ed è sbagliata se la si guarda per intero. Lo si è visto sulla molla
con il seme 7: dopo il primo tuffo la rete si è appiattita sullo zero,
rispettando la regola in ogni punto controllato, e le oscillazioni che
dovevano seguire non sono mai arrivate. Il rimedio è obbligare il pittore
all'ordine: un tratto conta nel voto soltanto quando quelli alla sua sinistra
sono già a posto.

`````

`````{tab} Superiore

Si tratta dello spectral bias già incontrato nella {doc}`sezione sul rendering
neurale </VisioneArtificiale/rendering-neurale>`: la velocità con cui una rete
densa apprende una componente di Fourier decresce con la frequenza
{cite}`rahaman2019spectral`, e in altri lavori lo stesso fenomeno prende il
nome di *frequency principle* {cite}`xu2020frequency`. Per una PINN è un
problema strutturale, perché molte soluzioni di interesse (fronti ripidi,
strati limite, regimi turbolenti) hanno una parte importante del loro contenuto
alle alte frequenze. Lo si attenua con gli stessi accorgimenti del rendering
neurale: *Fourier features* in ingresso, attivazioni periodiche, riscalamenti.

Lo spectral bias va però tenuto distinto da un'altra difficoltà con cui viene
spesso confuso, quella delle PDE **stiff** (rigide). La rigidezza è un rapporto
fra autovalori dell'operatore, e la componente «veloce» di un sistema stiff è
di norma un modo fortemente *smorzato*, cioè un decadimento rapido, non
un'oscillazione rapida. Esaurito il transitorio, la soluzione di un problema
stiff è liscia e a bassa frequenza, e per questo i metodi impliciti possono
avanzare con passi enormi. Si costruisce facilmente un problema la cui
rigidezza cresce di cinque ordini di grandezza mentre il contenuto in
frequenza della soluzione resta invariato. I problemi stiff restano comunque
difficili per le PINN, ma a causa del cattivo condizionamento descritto a
proposito del termine di fisica, non dello spectral bias.

Wang, Teng e Perdikaris misurano una rigidezza diversa da quella
dell'equazione: quella del flusso del gradiente nello {doc}`spazio dei parametri
</RetiNeurali/backpropagation>`, cioè dell'equazione
$\dot\theta = -\nabla_\theta\mathcal{L}$. La discesa del gradiente ne è il
passo di Eulero esplicito, stabile solo per $\eta < 2/\mu_{\max}$, dove
$\mu_{\max}$ è il massimo autovalore dell'hessiana. Secondo gli autori questa
rigidezza è dominata dal residuo della PDE, e da essa discende lo squilibrio
fra i termini della loss; quale legame ci sia fra la rigidezza di un'equazione
e quella del flusso della sua PINN resta per loro una domanda aperta
{cite}`wang2021understanding`. De Ryck e colleghi riconducono la difficoltà al
condizionamento dell'operatore {cite}`deryck2024operator`. Lo spectral bias
spiega invece i fronti ripidi e gli strati limite, che sono *localmente* ad
alta frequenza. Lo stesso vale per il transitorio iniziale di un problema
stiff.

C'è poi un caso, il più difficile, che lo spectral bias non copre affatto:
quello in cui la soluzione ha una discontinuità vera, come l'urto in una legge
di conservazione non viscosa. Qui l'equazione in forma forte non ha alcuna
soluzione classica, perché sull'urto la soluzione vera non è derivabile. La
rete, che è liscia per costruzione, calcola comunque un residuo, e qui sta tutto
il difetto: non impara lentamente, ma minimizza un problema diverso da quello
giusto.

La strada, in questo caso, è riscrivere il vincolo in forma **debole**. Invece
di chiedere $\mathcal{N}[u_\theta] = 0$ punto per punto, si chiede che il
residuo sia ortogonale a una famiglia di funzioni test, $\int_\Omega
\mathcal{N}[u_\theta]\,\varphi\,\mathrm{d}\mathbf{x} = 0$, e un'integrazione
per parti sposta le derivate da $u_\theta$ a $\varphi$, così che sull'urto la
soluzione non vada più derivata. Per l'equazione di Poisson $-\Delta u = q$ con
$u = 0$ sul bordo, per esempio, la forma debole chiede $\int_\Omega \nabla
u_\theta\cdot\nabla\varphi\,\mathrm{d}\mathbf{x} = \int_\Omega
q\,\varphi\,\mathrm{d}\mathbf{x}$ per ogni $\varphi$ nulla sul bordo. Di
$u_\theta$ compare soltanto la derivata prima, e la loss somma i quadrati degli
scarti di questa identità su una famiglia finita di funzioni test.

Su questo principio si fondano le *variational PINN* di Kharazmi, Zhang e
Karniadakis {cite}`kharazmi2019variational`, che nella versione *hp* usano come
funzioni test dei polinomi a tratti su una suddivisione del dominio, come negli
elementi finiti {cite}`kharazmi2021hp`. Per le leggi di conservazione ci sono
le *weak PINN* di De Ryck, Mishra e Molinaro {cite}`deryck2024wpinn`, che
impongono in forma debole le disuguaglianze di entropia, con funzioni test
anch'esse reti, in un problema di punto di sella. Affine, ma solo per i
problemi che derivano da un principio variazionale, è il *Deep Ritz* di E e Yu
{cite}`e2018deep`: per l'equazione di Poisson $-\Delta u = q$ la loss non è un
residuo ma l'energia $\int_\Omega \big(\tfrac{1}{2}|\nabla u_\theta|^2 -
q\,u_\theta\big)\mathrm{d}\mathbf{x}$, il cui minimo fra le funzioni nulle sul
bordo è la soluzione. L'ordine delle derivate richieste scende da due a uno.
Senza il vincolo al bordo l'energia non ha minimo (con $\int_\Omega q \neq 0$
una costante la manda a $-\infty$), e gli autori impongono il vincolo con una
penalità, $\beta \int_{\partial\Omega} u_\theta^2\,\mathrm{d}s$, cioè in forma
*soft*, come nelle PINN.

Sugli orizzonti temporali lunghi agisce invece un difetto specifico, che non
dipende dallo spectral bias. Non si tratta neppure di un accumulo di errore
passo dopo passo, tipico degli integratori sequenziali: qui di passi non ce ne
sono, perché l'ottimizzazione è globale nel tempo. La loss, sommando residui su
punti sparsi in tutto il dominio, non impone alcun **ordine causale**. Nulla
obbliga la rete a sistemare prima l'inizio dell'intervallo e poi il resto, e
l'informazione delle condizioni iniziali non viene propagata in avanti nel
tempo. Il residuo può così restare piccolo mentre la rete collassa su una
dinamica banale, plausibile punto per punto e sbagliata nel complesso. Lo
correggono la decomposizione sequenziale nel tempo di Krishnapriyan e colleghi,
già citata a proposito del condizionamento, che addestra una finestra temporale
per volta, e i pesi causali di Wang, Sankaran e Perdikaris
{cite}`wang2024respecting`. Questi pesi restano all'interno di un'unica
ottimizzazione, sono calcolati a gradiente fermo e fanno contare il residuo di
un istante soltanto quando quelli degli istanti che lo precedono sono già
piccoli.

`````

Il rimedio che obbliga la rete a procedere in ordine nel tempo consiste nel
pesare il residuo di ogni istante in base a quanto bene sono già risolti gli
istanti precedenti, come mostra la {numref}`fig-pesi-causali`.

```{figure} ../figures/pesi-causali.svg
:name: fig-pesi-causali
:alt: "Due file di 20 barre, una per istante di collocazione fra t = 0 e t = 10. In alto un residuo di esempio: piccolo negli istanti già risolti, grande in quelli dopo, con un fronte che avanza verso destra. In basso i pesi causali calcolati con la formula: accesi fino al fronte e spenti poco oltre, così che l'addestramento lavori su un istante solo quando quelli prima sono a posto. La figura si ferma con il fronte a metà dell'intervallo."
:width: 100%

I pesi causali su un residuo di esempio. In alto il residuo, piccolo negli
istanti già risolti e grande dopo il fronte; in basso i pesi calcolati con la
formula di Wang, Sankaran e Perdikaris, accesi fino al fronte e spenti poco
oltre. Man mano che il fronte avanza, i pesi si accendono un istante dopo
l'altro.
```

Resta da ripetere il confronto con i solutori classici. Consideriamo un
problema *standard*: equazione nota, forma regolare, nessun dato sperimentale
da conciliare con la legge. Su un problema simile il solutore classico visto in
apertura di capitolo, se implementato bene, è più rapido di ordini di grandezza
ed è più preciso. Del solutore classico esistono due versioni mature. Le
differenze finite dispongono i punti della griglia in righe e colonne regolari,
mentre gli elementi finiti suddividono la regione in tanti triangoli (o
tetraedri, nello spazio) e possono quindi seguire una forma qualsiasi. Nel
confronto sistematico di Grossmann e colleghi con gli elementi finiti, le PINN
nel complesso non li battono né nel tempo necessario per arrivare alla
soluzione né nell'accuratezza; in qualche prova la rete, una volta addestrata,
è più rapida, ma soltanto a dare il valore in punti nuovi
{cite}`grossmann2024can`.

Il solutore classico ha anche una proprietà che a una rete addestrata manca
del tutto: si dimostra, sotto ipotesi che si possono verificare prima di
cominciare il calcolo, che infittendo la griglia l'errore diminuisce, e si sa
anche di quanto.

Una PINN che impiega minuti dove un solutore maturo impiega millisecondi, e che
ogni tanto fallisce senza preavviso, rappresenta quindi un passo indietro. In
definitiva [il vantaggio delle PINN, quando c'è, sta in tre casi]{.pt-matita}:
quando misure e leggi vanno usate insieme per rispondere alla stessa domanda;
quando la risposta dipende da così tante grandezze che la griglia
richiederebbe più punti di quanti un computer ne possa gestire; e quando il
problema è inverso.

## Gli operatori neurali: imparare il mestiere, non il compito

Resta un limite più profondo di tutti quelli visti finora, e superarlo apre la
direzione di ricerca più promettente. Una PINN risolve un problema, e uno
soltanto: è come se, per ogni caffè che parte da una temperatura diversa, si
dovesse ripetere da capo tutto il lavoro.

Al termine dell'addestramento, infatti, restano fissati per sempre cinque
elementi del problema, e l'esempio della sbarra di ferro li illustra tutti e
cinque. La posizione della sbarra, la sua lunghezza e il tempo per cui
la si osserva definiscono la regione in cui si cerca la soluzione, cioè il
dominio. La temperatura della sbarra prima che tutto cominci è la condizione
iniziale. Ciò che si tiene a contatto con i due capi, una fiamma da una parte e
un blocco di ghiaccio dall'altra, costituisce le condizioni al contorno. Ciò
che scalda la sbarra dall'interno, per esempio una resistenza elettrica che la
percorre tutta, è la sorgente; dove nulla scalda, la sorgente vale zero, che è
pur sempre un valore deciso in partenza. Il materiale di cui la sbarra è
fatta, infine, stabilisce quanto in fretta il calore vi si propaga, e
corrisponde ai coefficienti dell'equazione.

Basta cambiarne uno solo, per esempio spostando la fiamma o passando dal ferro
al rame, e la rete va riaddestrata da capo.

La {numref}`fig-quattro-ingredienti` disegna quattro dei cinque elementi,
ciascuno al suo posto.

```{figure} ../figures/quattro-ingredienti.svg
:name: fig-quattro-ingredienti
:alt: "Un rettangolo: in orizzontale la posizione lungo la sbarra, in verticale il tempo, che sale. Il rettangolo intero è etichettato «il dominio». Il suo lato di sotto, marcato in ocra, è «la condizione iniziale: com'era calda prima che tutto cominciasse». I due fianchi, marcati in terracotta, sono le «condizioni al contorno», e portano l'uno l'etichetta «la fiamma», l'altro «il ghiaccio». Dentro il rettangolo otto crocette in teal, sparse e mai appoggiate a un bordo, sono «la sorgente: che cosa la scalda da dentro, in ogni punto e in ogni istante». Il lato di sopra è l'unico lasciato con il tratto sottile del bordo, e sopra di lui c'è scritto che lì non si impone niente, perché la temperatura finale non è un dato: è ciò che si cerca."
:width: 100%

Il rettangolo è il dominio: la sbarra da un capo all'altro, e il tempo per cui
la si guarda. La condizione iniziale sta sul lato di sotto, le condizioni al
contorno sui due fianchi, la sorgente dappertutto dentro. In cima non c'è
niente, e non è una dimenticanza: la temperatura all'istante finale non è un
dato del problema, è ciò che si cerca. I coefficienti non hanno un lato perché
non stanno sul bordo: stanno nell'equazione che vale in ogni punto del
rettangolo.
```

`````{tab} Elementare

Chi ha risolto un problema di fisica conosce la risposta a quel problema; chi
ha imparato il *metodo*, invece, risolve anche problemi che non ha mai visto,
purché somiglino a quelli su cui si è esercitato, e senza ricominciare ogni
volta da capo.

Esiste una famiglia di reti che impara proprio il metodo. Invece della
*soluzione* di un problema, queste reti imparano il procedimento che porta
dalla domanda alla risposta: ricevono una temperatura di partenza, anche una
mai vista purché simile a quelle degli esempi, e un materiale che lascia
passare il calore più o meno in fretta, e restituiscono subito la curva, senza
essere riaddestrate. La curva è un'approssimazione, buona ma non esatta, e
arriva in un istante. [La rete ha imparato il mestiere, non il singolo
compito]{.pt-matita}, e può riusarlo all'infinito.

Il mestiere, però, ha i suoi confini, come quello di una persona. Chi si è
esercitato sulle sbarre di ferro che si scaldano non sa per questo come si
raffredda una stanza; la rete, invece, portata fuori dal terreno su cui si è
allenata, risponde lo stesso, con la stessa sicurezza, e risponde male. Per i
problemi in cui piccoli cambiamenti della domanda producono piccoli cambiamenti
della risposta, si dimostra che esiste una rete abbastanza grande da svolgere
quel mestiere; quanto grande debba essere, e se l'addestramento riesca a
trovarla, la dimostrazione non lo dice.

Queste reti si chiamano **operatori neurali** (*neural operators*):
«operatore» è il nome che i matematici danno a un procedimento che riceve un
oggetto intero, come una curva, e ne restituisce un altro.

`````

`````{tab} Superiore

Un operatore neurale approssima una mappa $\mathcal{G}: \mathcal{A} \to
\mathcal{U}$ tra **spazi di funzioni**: [l'ingresso non è un vettore ma una
funzione intera]{.pt-matita} (il campo delle condizioni iniziali, dei
coefficienti, della sorgente) e l'uscita è la funzione soluzione. Due
architetture hanno segnato il campo. Il **DeepONet** di Lu, Jin, Pang, Zhang e
Karniadakis poggia sul teorema di approssimazione universale *degli operatori*,
dimostrato da Tianping Chen e Hong Chen nel 1995 per operatori continui su un
compatto di funzioni. Come tutti i teoremi di quella famiglia, anche questo
dice che una rete abbastanza grande esiste, non quanto debba essere grande
{cite}`chen1995universal`. Nel DeepONet una rete *branch* codifica la funzione
d'ingresso campionata su un insieme di sensori, una rete *trunk* codifica il
punto di query, e il loro prodotto scalare dà il valore della soluzione in quel
punto {cite}`lu2021learning`. In formule, con $m$ sensori fissi $\mathbf{x}_1,
\dots, \mathbf{x}_m$, $\mathcal{G}(a)(\mathbf{y}) \approx \sum_{k=1}^{p}
b_k\big(a(\mathbf{x}_1), \dots, a(\mathbf{x}_m)\big)\,\tau_k(\mathbf{y})$, dove
le $b_k$ sono le uscite della rete branch e le $\tau_k$ quelle della rete trunk
(il preprint è del 2019, la rivista del 2021). Il **Fourier Neural Operator**
di Li, Kovachki e colleghi parametrizza il nucleo integrale direttamente nello
spazio di Fourier {cite}`li2021fourier`: ogni strato trasforma, tiene le sole
frequenze basse e le ripesa con parametri appresi, antitrasforma. Le alte
frequenze non sono perdute per sempre, altrimenti l'intera rete si
comporterebbe come un filtro passa-basso: a rigenerarle sono le nonlinearità
fra uno strato e l'altro, mentre la trasformazione lineare che scorre accanto
al ramo spettrale porta avanti quello che il taglio lascia fuori. Uno strato è
$v_{\ell+1}(\mathbf{x}) = \sigma\big(\mathbf{W}_\ell\,v_\ell(\mathbf{x}) +
\mathcal{F}^{-1}\big(\mathbf{R}_\ell \cdot
\mathcal{F}v_\ell\big)(\mathbf{x})\big)$, con $\mathcal{F}$ la trasformata di
Fourier, $\mathbf{R}_\ell$ un tensore di pesi complessi che agisce sui soli
$k_{\max}$ modi più bassi, $\mathbf{W}_\ell$ un'applicazione lineare punto per
punto e $\sigma$ l'attivazione (preprint del 2020, conferenza ICLR del 2021).
Gli autori lo presentano come *invariante alla risoluzione* (lo si addestra su
una griglia e lo si valuta su un'altra), e su Navier–Stokes il riassunto
dell'articolo dichiara un'inferenza fino a circa tre ordini di grandezza più
rapida dei solutori tradizionali; il tempo misurato nel corpo dell'articolo,
nel confronto con il solutore pseudospettrale, indica invece un fattore 440.

Quel numero va però letto con la stessa cautela che si applica alle PINN,
perché il confronto non è a parità di accuratezza. Il solutore pseudospettrale
è quello che ha *generato* i dati di addestramento, e nella tabella
dell'accuratezza dello stesso articolo l'errore relativo dell'operatore, alle
due viscosità più basse fra quelle provate, è compreso fra l’8% e il 19%, a
seconda di quanti esempi di addestramento la rete riceve. Sui tempi misurati di
nuovo da altri si tornerà poco più avanti, dopo i modelli meteorologici. La
rassegna di McGreivy e Hakim dà la misura del problema: fra gli articoli che
dichiarano di battere un metodo numerico classico, ne trova 60 su 76 che si
confrontano con una baseline debole {cite}`mcgreivy2024weak`. Gli operatori
neurali restano la direzione più interessante di tutte, ma nemmeno le loro
velocità dichiarate fanno eccezione a questa cautela.

`````

Torniamo ora alla meteorologia, dove i modelli neurali prevedono il tempo dei
dieci giorni successivi su tutto il pianeta in meno di un minuto, mentre i
centri di calcolo tradizionali integrano le equazioni per ore su un
supercomputer. Questi modelli sono costruiti con la stessa idea: reti che hanno
imparato *il metodo*, cioè come l'atmosfera passa da uno stato al successivo,
invece della singola risposta.

Le loro architetture sono diverse. GraphCast è una rete a grafo costruita su
una maglia che avvolge la sfera {cite}`lam2023graphcast`; FourCastNet discende
dal Fourier Neural Operator {cite}`pathak2022fourcastnet`, che lavora
scomponendo in onde ciò che riceve. Come un accordo si scompone nelle note che
lo formano, così una mappa di temperature si scompone in ondulazioni, alcune
larghe e lente, altre piccole e fitte, e la rete lavora su queste ondulazioni
invece che sui singoli punti. Nessuno dei due modelli ha una legge fisica nella
loss: a farli funzionare è il procedimento imparato dai dati. La qualità delle
previsioni è competitiva: rispetto al miglior sistema deterministico operativo,
GraphCast fa meglio sul 90% dei 1380 bersagli di verifica su cui gli autori lo
valutano.

Un risultato simile va però considerato con prudenza, e non soltanto perché
restano aperte questioni serie: gli eventi estremi, che sono rari e quindi poco
rappresentati nei dati su cui il modello si è addestrato; l'affidabilità quando
la previsione si spinge lontano nel tempo; e il fatto che un modello di questo
tipo, non contenendo alcuna legge, può restituire uno stato dell'atmosfera che
la fisica non ammetterebbe.

Una seconda cautela, di natura diversa, riguarda le velocità dichiarate, e vale
ben oltre la meteorologia. Restiamo sul Fourier Neural Operator, ma lasciamo i
modelli meteorologici per il problema di prova con cui quella famiglia di reti
si è fatta conoscere, un fluido in due dimensioni. Nel
riassunto dell'articolo che lo propone si legge «fino a tre ordini di grandezza
più rapido dei solutori tradizionali», cioè mille volte; qualche pagina dopo,
nello stesso articolo, il tempo misurato indica un vantaggio di
quattrocentoquaranta volte. In
quel confronto, però, il metodo classico lavorava a una risoluzione molto più
fine, e dava quindi una risposta più precisa.

Quando altri ricercatori hanno ripetuto il confronto a parità di precisione,
cioè chiedendo ai due metodi la stessa accuratezza e misurando poi i tempi, il
vantaggio è sceso a sette volte {cite}`mcgreivy2024weak`, per di più con la
rete su una scheda grafica e il metodo classico su un portatile. Un fattore
sette è ancora un buon guadagno; fra sette e mille, però, c'è la differenza fra
un miglioramento e una rivoluzione.

## Congedo: far collaborare conoscenza e dati

Le PINN, alla fine, valgono più come *simbolo* che come tecnica: non chiedono di
scegliere fra la conoscenza umana e i dati. Per secoli la scienza ha scritto
leggi e le ha risolte, da ultimo al computer; nel decennio
abbondante che va dalla svolta del deep learning, attorno al 2012, a oggi, il
machine learning ha spesso fatto l'opposto, lasciando che la struttura
emergesse dai dati, con vincoli leggeri come le simmetrie delle convoluzioni e
dei grafi, e senza le leggi della fisica. Le PINN indicano una terza strada:
[mettere la legge scritta a mano e il dato misurato nella stessa funzione di
costo]{.pt-matita} (l'altro nome della loss), e lasciare che si correggano a
vicenda. La fisica colma le lacune che i dati lasciano scoperte; i dati
correggono la fisica dove il modello è incompleto.

Gli operatori neurali portano l'idea su un altro piano, perché imparano il
procedimento invece del singolo problema; di norma, però, lo imparano dai soli
dati, come i modelli meteorologici. La legge rientra nella loss soltanto in
varianti costruite apposta, come gli operatori neurali informati dalla fisica
{cite}`li2024physics` e i DeepONet informati dalla fisica
{cite}`wang2021learning`, che sommano il residuo dell'equazione allo scarto
sugli esempi, oppure lo usano al posto degli esempi quando questi mancano.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il caso in cui le PINN sono più naturali è il problema inverso: misurare ciò
  che è misurabile e ricavare il resto dalla legge, come la pressione dentro un
  vaso sanguigno a partire dal filmato di un tracciante iniettato nel sangue
  {cite}`raissi2020hidden`. Il metodo funziona perché le leggi della fisica
  legano fra loro le grandezze: chi ne conosce una ovunque sa già qualcosa
  delle altre. Non sa tutto, però: dove la macchia è uniforme il filmato non
  dice niente della corrente, e della pressione si ricavano i dislivelli, non
  il livello.
- Le applicazioni più promettenti sono la ricostruzione del flusso del sangue e
  dei fluidi a partire da immagini (finora su dati simulati) e la stima delle
  proprietà nascoste di un materiale. Per ricavare la struttura del sottosuolo
  dalle onde dei terremoti si sta ancora sperimentando, e per ora i metodi
  classici restano difficili da battere. I grandi modelli che prevedono il tempo
  su tutto il pianeta in un minuto scarso, invece, non sono PINN: non hanno
  nessuna legge nel punteggio, e hanno imparato soltanto da decenni di mappe del
  tempo passato.
- I limiti, detti senza indulgenza {cite}`krishnapriyan2021characterizing`. Il
  metodo può fallire anche su problemi facili. La manopola che bilancia le due
  squadre del tiro alla fune va cercata per tentativi, oppure fatta ristimare
  durante l'addestramento guardando quanto strattona ciascuna squadra. Resta
  poi un problema che nessuna posizione della manopola risolve, perché basta un
  ritocco invisibile della curva a cambiare del tutto la forza con cui tira la
  squadra della fisica; vi si rimedia partendo da una legge addolcita, da
  irrigidire poco alla volta. La rete impara in fretta le forme d'insieme e
  procede a fatica sui dettagli fini (il pittore che lascia le foglie per
  ultime), e su un bordo netto serve un voto dato su una macchia intera. Sulle
  durate lunghe la rete va obbligata a procedere in ordine, dall'inizio alla
  fine. Soprattutto, come si è visto sulla molla, un punteggio basso non
  garantisce una risposta giusta.
- Sui problemi ordinari il solutore classico vince quasi sempre, in velocità,
  in precisione e in garanzie: le PINN lo affiancano, non lo sostituiscono.
- Il passo successivo sono le reti che imparano il metodo invece del singolo
  compito: una volta addestrate rispondono a qualunque situazione simile senza
  ricominciare da capo, con una risposta approssimata ma buona, e per questo
  certe previsioni meteorologiche si ottengono in secondi anziché in ore. Di
  solito queste reti imparano il metodo dai soli esempi, senza la legge nel
  punteggio. Fuori dal terreno su cui si sono allenate, però, rispondono lo
  stesso, con la stessa sicurezza, e sbagliano.
- I confronti di velocità che si leggono in giro vanno verificati. Il caso più
  istruttivo non riguarda la meteorologia, ma il problema di prova con cui
  quella famiglia di reti si è fatta conoscere: lì il metodo dichiarato mille
  volte più rapido di quello classico, quando il confronto è stato ripetuto a
  parità di precisione, è risultato sette volte più rapido
  {cite}`mcgreivy2024weak`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il problema inverso è il caso in cui la formulazione delle PINN è più
  naturale: si stimano grandezze che raramente si possono misurare (la
  pressione in un aneurisma) da ciò che si misura, imponendo la fisica come
  vincolo {cite}`raissi2020hidden`, purché i dati le identifichino (la velocità
  solo dove $\nabla c \neq \mathbf{0}$, la pressione solo a meno di una
  costante). Il parametro ignoto diventa una variabile addestrabile, stimata
  *insieme* alla soluzione. Il vantaggio sui metodi classici è di uniformità,
  non di complessità: lo stato aggiunto dà il gradiente in due risoluzioni
  {cite}`plessix2006adjoint`, e sui propri problemi di riferimento ODIL usa da
  due a cinque ordini di grandezza di calcolo in meno della PINN
  {cite}`karnakov2024discrete`.
- Le PINN hanno dato prove solide nella ricostruzione di campi di flusso da
  immagini di un tracciante (nel lavoro fondativo, su dati simulati) e nella
  stima di parametri di materiali da poche misure. In geofisica sono ancora
  oggetto di ricerca, e l'inversione di forma d'onda classica resta difficile
  da battere. I grandi modelli meteorologici neurali sono appresi dai dati di
  rianalisi, senza fisica nella loss, e non sono PINN.
- I limiti {cite}`krishnapriyan2021characterizing`. Le PINN possono fallire
  anche su PDE semplici. La loss multi-obiettivo va bilanciata, per tentativi
  oppure ristimando i coefficienti dalle statistiche dei gradienti o dal nucleo
  tangente. Lo spectral bias rallenta l'apprendimento di fronti ripidi e strati
  limite. Le PDE stiff sono ostili per il condizionamento, non per lo spectral
  bias (De Ryck e colleghi riconducono la difficoltà al condizionamento
  dell'operatore {cite}`deryck2024operator`), e il flusso del gradiente di una
  PINN è rigido di per sé, con i gradienti dei vari termini squilibrati fra
  loro {cite}`wang2021understanding`. Sugli orizzonti lunghi manca l'ordine
  causale, e un residuo piccolo non implica una soluzione corretta (lo si è
  misurato sulla molla della legge dentro la loss). Sui problemi standard i
  solutori classici vincono quasi sempre in velocità, accuratezza e garanzie
  {cite}`grossmann2024can`.
- Gli operatori neurali imparano il procedimento, non il singolo problema: la
  mappa condizioni → soluzione, riusabile senza riaddestrare (DeepONet
  {cite}`lu2021learning` e Fourier Neural Operator {cite}`li2021fourier`), di
  norma dai soli dati; la fisica entra nella loss soltanto in varianti come PINO
  e i DeepONet informati dalla fisica. I fattori di accelerazione dichiarati
  vanno però verificati a parità di accuratezza: il 1000× dell'FNO diventa 440×
  nel corpo dell'articolo e 7× in una replica indipendente
  {cite}`mcgreivy2024weak`.
- La direzione indicata dalle PINN non sostituisce la conoscenza umana con i
  dati, ma li fa collaborare nella stessa funzione di costo.
```

`````

Grafi, cataloghi di prodotti da consigliare, serie storiche, equazioni della
fisica: ogni volta la stessa matematica si è adattata alla struttura di un
dominio, e con le PINN a quella di una legge. Il {doc}`capitolo su MLOps
</MLOps/overview>` pone una domanda diversa: non chiede più che cosa un modello
riesca a imparare, ma che cosa gli succeda il giorno dopo, quando smette di
essere un esperimento e diventa un servizio che qualcuno usa; dopo vengono il
perché delle sue decisioni e ciò che dobbiamo a chi le subisce.
