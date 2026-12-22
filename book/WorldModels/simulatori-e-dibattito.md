---
titolo_ricerca: "Video generativi e world model: Sora e il dibattito"
descrizione: "Se i video generativi come Sora siano world model, se gli LLM ne
  hanno uno (la scacchiera nella macchina) e dove i world model lavorano già."
---
# Simulare il mondo: video generativi e un dibattito aperto

Il 15 febbraio 2024 OpenAI presenta Sora, un modello che, a partire da una
descrizione testuale, genera video fotorealistici della durata massima di un
minuto. La sua architettura è già stata descritta nella {doc}`sezione sui
diffusion transformer </ModelliDiffusione/diffusion-transformer>`; qui
interessa che cosa Sora dimostri. Il rapporto tecnico che lo accompagna
{cite}`brooks2024video` ha per titolo una tesi: *Video generation models as
world simulators*, i modelli di generazione video come simulatori di mondo. Si
tratta di un documento aziendale, non di un articolo sottoposto a revisione, e
chi lo pubblica ha scelto anche le dimostrazioni che contiene.

La tesi è dichiarata nell'ultima riga del rapporto: aumentare ancora la scala
dei modelli video è «una strada promettente verso lo sviluppo di simulatori
capaci del mondo fisico e digitale». A sostegno, il rapporto elenca alcune
capacità che a suo dire sono *emerse* senza essere state programmate: la
coerenza tridimensionale delle scene, gli oggetti che continuano a esistere
quando escono dall'inquadratura, le pennellate che un pittore lascia sulla tela
e che restano al loro posto.

Poco più in basso, però, lo stesso rapporto mostra un video in cui la tesi
vacilla. Un bicchiere si solleva da solo e si inclina; il liquido si stende sul
tavolo come una lastra, mentre quello rimasto nel bicchiere non cade nemmeno
quando il vetro, a mezz'aria, è coricato su un fianco; infine il bicchiere
ricade senza rompersi. Gli autori lo ammettono apertamente: il modello «non
simula accuratamente la fisica di molte interazioni di base, come il vetro che
va in frantumi», e quando nella scena qualcuno mangia qualcosa l'azione «non
produce sempre il cambiamento di stato corretto».

Quel video pone la domanda centrale del campo: un video che *sembra* vero
dimostra che il modello ha *capito* il mondo, o soltanto che ha imparato a
imitarne le apparenze? La storia della pittura offre un esempio della
differenza: i pittori fiamminghi del Quattrocento rendevano la luce nel vetro
quasi due secoli prima che Snell scrivesse la legge della rifrazione, nel 1621.
[Copiare bene un fenomeno e possederne il meccanismo sono due cose
diverse]{.pt-matita}, e in una rete neurale distinguere l'una dall'altra è più
difficile che in un quadro.

## Mondi da guardare, mondi da giocare

Un video, per quanto perfetto, si può soltanto guardare: il futuro che mostra è
già deciso. Nel 2024 un gruppo di Google DeepMind compie il passo successivo
con **Genie** {cite}`bruce2024genie`, presentato alla conferenza ICML e
premiato fra i migliori articoli dell'anno. Genie non genera *video*, ma
**ambienti interattivi**: mondi in cui, a ogni fotogramma, è chi gioca a
decidere la mossa, e il modello risponde generando il fotogramma coerente con
quella mossa.

I dati di addestramento sono sorprendentemente poveri: soltanto video, e
nessuno ha detto al modello quali tasti premessero i giocatori. Sono circa
30.000 ore di videogiochi a piattaforme, quelli in due dimensioni in cui i
personaggi corrono e saltano come in Super Mario, selezionate da una raccolta
iniziale di 244.000 ore scaricate da internet.

`````{tab} Elementare

Guardare un film e giocare a un videogioco sono due cose diverse: il film va
avanti da solo, mentre il videogioco deve rispondere alle *tue* mosse. Se premi
«salta» sull'orlo di un burrone, una mossa che nessuno aveva previsto, il gioco
deve sapere *che cosa succede dopo*, e deve saperlo in ogni situazione
possibile: deve avere, in qualche forma, un modello del suo piccolo mondo.
Genie genera videogiochi, e lo fa senza un motore di gioco. Dietro non c'è un
programma con le regole scritte da qualcuno, ma una rete che ha imparato quelle
regole guardando.

La sorpresa è che a Genie nessuno ha mai mostrato un joystick. Come fa, allora,
a sapere quali comandi esistono? I ricercatori gli impongono una regola severa:
per spiegare che cosa cambia fra un fotogramma e il successivo può usare
soltanto otto «mosse tipiche», e quali siano le otto più utili deve scoprirlo
da solo, guardando migliaia di ore di partite. Otto è un numero scelto da loro,
pensando a chi poi avrebbe giocato: un joystick con cento pulsanti sarebbe
ingovernabile.

Da un fotogramma all'altro cambiano molte più cose di otto: l'acqua che scorre
sullo sfondo, il nemico che avanza, il corpo che ricade a terra dopo il salto.
Per questo nelle otto mosse [entra soltanto ciò che dipende da chi
gioca]{.pt-matita}. Al resto pensa la parte della rete che disegna il
fotogramma successivo, che ha visto migliaia di cadute. Le otto mosse diventano
così i pulsanti di un joystick che Genie si è costruito senza istruzioni.

Quando giochi, scegli un numero da 1 a 8, e scopri provando che il pulsante 3
vuol dire «salta», come succede davanti a una console senza libretto di
istruzioni.

`````

`````{tab} Superiore

Genie, con circa 11 miliardi di parametri in totale, è composto da tre moduli:
un *tokenizer* video, che comprime i fotogrammi in token discreti; un **modello
di azioni latenti**; e un **modello di dinamica**, di gran lunga il più grande
dei tre, che predice i token del fotogramma successivo. Tutti e tre sono
Transformer spazio-temporali, con l'attenzione causale nel tempo. Il
tokenizer è un autoencoder a quantizzazione vettoriale (VQ-VAE). Anche il
modello di azioni latenti è un VQ-VAE, addestrato a ricostruire il fotogramma
successivo a partire dai precedenti e da un'azione scelta in un codebook
minuscolo. Il modello di dinamica, infine, è un Transformer di tipo MaskGIT:
riempie i token mascherati del fotogramma successivo in più passate, anziché
uno alla volta. L'addestramento procede in due fasi: prima si addestra il
tokenizer, poi il modello di azioni latenti e quello di dinamica insieme
{cite}`bruce2024genie`.

Dal punto di vista concettuale il modulo centrale è il secondo, che affronta
l'assenza di etichette: i video di internet non dicono quale azione sia stata
eseguita. Genie tratta questa azione come una variabile latente *discreta*, e
la inferisce:

$$
\mathbf{z}_t = \mathrm{tok}(\mathbf{x}_{1:t}),
\qquad
\tilde{a}_t = q\big(f_\phi(\mathbf{x}_{1:t+1})\big) \in \{1, \dots, 8\},
\qquad
\hat{\mathbf{z}}_{t+1} = g_\theta\big(\mathbf{z}_{1:t},\, \tilde{a}_{1:t}\big),
$$

dove $\mathbf{x}_{1:t+1}$ sono i fotogrammi osservati fino al tempo $t+1$, e
$\mathrm{tok}$ è il tokenizer, il primo dei tre moduli. Il tokenizer è causale
nel tempo: trasforma ogni fotogramma in un piccolo numero di token discreti
$\mathbf{z}_t$ tenendo conto anche dei fotogrammi che lo precedono, anziché
elaborare un'immagine alla volta. Ha il ruolo del VAE nel world model di Ha e
Schmidhuber, ma con un vocabolario finito invece di 32 numeri continui. La
funzione $f_\phi$ è un encoder che riassume la transizione dal fotogramma $t$
al $t+1$, e $q$ è una quantizzazione vettoriale su un codebook di appena
$|\mathcal{A}| = 8$ codici, un tetto fissato dagli autori perché le azioni
restino poche e gestibili da un giocatore umano. Infine $g_\theta$ è il
modello di dinamica, che predice i token del fotogramma successivo a partire
dai token del passato *e* dall'azione latente $\tilde{a}_t$.

È il decoder del tokenizer a riportare i token in pixel: il modello di dinamica
non vede mai un pixel e non ne produce mai uno. Il ruolo decisivo spetta al
collo di bottiglia. Durante l'addestramento un altro decoder, quello del
modello di azioni latenti, deve ricostruire il fotogramma successivo dai soli
fotogrammi passati e dall'azione latente, che porta tre bit per passo, quanti
ne servono per distinguere otto codici. Ciò che si ricava già dal passato non
ha bisogno di quei tre bit, e per questo [$\tilde{a}_t$ è spinta a codificare
il *cambiamento controllabile* (la mossa) e a lasciare tutto il resto (sfondo,
fisica, inerzia) al modello di dinamica]{.pt-matita}. In inferenza del modello
di azioni latenti si conserva soltanto il codebook, e a scegliere l'azione,
fotogramma per fotogramma, è l'utente.

Le azioni apprese mantengono un significato coerente anche in ambienti mai
visti. Inoltre, se si addestra lo stesso schema su video di manipolazione
robotica (il dataset RT-1), emergono allo stesso modo azioni coerenti senza
alcuna etichetta: è un indizio che il procedimento non è legato ai videogiochi
a piattaforme.

GameNGen di Valevski e colleghi {cite}`valevski2025diffusion` segue la strada
opposta, e per contrasto aiuta a capire Genie. Si tratta di un modello di
diffusione condizionato alle azioni, addestrato sulle partite registrate di un
agente di reinforcement learning che gioca a *DOOM*. Simula il gioco a 20
fotogrammi al secondo su una sola TPU e produce brevi clip che i valutatori
umani distinguono da quelle vere poco meglio del caso. In GameNGen le azioni
sono osservate e non inferite, e il gioco è uno solo: è un motore di gioco
neurale, non un modello che impara da video qualsiasi.

`````

I successori di Genie sono arrivati in fretta, e di questi conta soltanto la
struttura, perché i dettagli invecchiano presto. Come per Sora serve cautela:
la fonte sono annunci sul blog di DeepMind, e manca un articolo che descriva il
modello. Due tappe sono importanti. La prima è **Genie 2** (4 dicembre 2024),
che abbandona il disegno piatto a due dimensioni: a partire da una singola
immagine genera mondi a tre dimensioni, esplorabili con tastiera e mouse, con
acqua, fumo e gravità, e coerenti fino a un minuto
{cite}`parkerholder2024genie2`. La seconda è **Genie 3** (5 agosto 2025), che
genera il mondo in tempo reale, a 24 fotogrammi al secondo, mentre lo si
attraversa; lo mantiene coerente per qualche minuto e accetta eventi richiesti
con una frase, come «fa’ piovere» o «aggiungi un cane»
{cite}`parkerholder2025genie3`.

I limiti, che gli autori stessi elencano, contano più delle immagini
spettacolari: sono questi a separare una dimostrazione da un prodotto. Le
sessioni durano qualche minuto. Il repertorio dei comandi è ristretto:
scarseggiano le azioni possibili, non i luoghi in cui andare. Un testo
leggibile compare nella scena quasi soltanto se è stato scritto nella
descrizione di partenza. Infine, far agire più agenti autonomi nello stesso
mondo resta difficile.

## La scacchiera nella macchina: gli LLM hanno un world model?

Genie *deve* avere un modello del suo mondo per costruzione, perché questa è
la sua unica funzione. La domanda diventa più difficile quando la
rivolgiamo ai modelli di linguaggio, gli LLM {cite}`brown2020language`. Questi
modelli sono addestrati a fare una cosa sola: prevedere la parola successiva,
o per la precisione il token successivo, cioè il frammento di parola con cui
lavorano. Il tentativo meglio controllato di rispondere con i dati,
anziché con gli slogan, è un esperimento su un gioco da tavolo.

Nel 2023 Kenneth Li e colleghi pubblicano alla conferenza ICLR l'esperimento
oggi noto come **Othello-GPT** {cite}`li2023emergent`. Fra gli autori ci sono
David Bau, Fernanda Viégas e Martin Wattenberg, nomi noti
dell'interpretabilità, il campo che studia che cosa succede dentro una rete.

I ricercatori prendono un piccolo GPT, con 8 strati e la stessa architettura
dei modelli di linguaggio, e lo addestrano su un solo tipo di testo: sequenze
di mosse del gioco dell'Otello, scritte come elenchi di caselle («F5, D6, …»).
Le partite sono venti milioni, tutte generate da un programma.

Tutto l'esperimento si fonda sulle regole del gioco. Nell'Otello si posano
pedine su una griglia di 64 caselle, e una mossa è valida soltanto se accerchia
almeno una pedina avversaria, che allora cambia colore. Per questo le caselle
in cui si può posare una pedina cambiano a ogni turno, e dipendono dalla
disposizione dell'intero tavoliere, la scacchiera di questo gioco.

Il modello, però, non ha mai visto una scacchiera, non conosce le regole e non
sa che esistono pedine bianche e nere: per lui le mosse sono token, come le
parole di una frase. Eppure, alla fine dell'addestramento, propone mosse
*legali* con un tasso d'errore dello 0,01%: una mossa illegale ogni diecimila.

A questo punto la domanda è come ci riesca: accumulando statistiche
superficiali sulle sequenze (dopo «F5, D6» viene spesso «C3»), oppure
costruendosi dentro, da qualche parte, una scacchiera?

`````{tab} Elementare

C'è una persona che non ha mai visto una scacchiera e ha soltanto *ascoltato*
migliaia di radiocronache di partite: lunghe file di nomi di caselle, e
nient'altro. Dopo anni di ascolto sa continuare una radiocronaca con mosse che
gli arbitri non contestano mai. Nella sua testa c'è una scacchiera immaginaria,
o soltanto un orecchio straordinario per le frasi tipiche?

Con una persona non potremmo saperlo; con una rete sì, perché possiamo
guardarle dentro. La rete elabora ogni mossa in otto tappe di calcolo, una dopo
l'altra, che si chiamano *strati*. Ogni strato produce una fila di numeri che
si possono leggere uno per uno: è l'attività interna della rete, l'unica cosa
che la rete abbia in testa. Gli autori la studiano in due passi.

Nel primo passo addestrano un piccolo «lettore del pensiero», una seconda rete
che, guardando soltanto quei numeri, deve indovinare dove sono le pedine. Ne
provano due. Il lettore più semplice si limita a fare somme pesate di quei
numeri, e capisce poco: sbaglia circa una casella su cinque, poco meglio di
quanto sbaglierebbe leggendo una rete che non ha mai imparato niente. Un
lettore con un passaggio di calcolo in più, invece, scende sotto le 2 caselle
su 100.

Poco dopo si è scoperto che al lettore semplice bastava cambiare domanda:
invece di chiedere, casella per casella, «nera, bianca o vuota?», doveva
chiedere «mia, dell'avversario o vuota?». L'informazione su come è disposta la
scacchiera, dunque, *dentro la rete c'è*, anche se l'addestramento non l'ha mai
richiesta; quanto sia facile estrarla, però, dipende da chi la cerca e da come
la chiede.

Il secondo passo, il più bello, è il test del falso ricordo. Gli sperimentatori
intervengono su quei numeri e li ritoccano in modo da far cambiare colore a una
pedina *nella mente* della rete, mentre la sequenza di mosse resta identica. Se
la scacchiera interna fosse un semplice ornamento, le mosse proposte non
cambierebbero. Invece cambiano, e cambiano in modo coerente con la scacchiera
contraffatta: la rete gioca in base a ciò che «crede» di vedere. [La rete,
quindi, non ripete sequenze a pappagallo: dentro di sé ha un piccolo mondo, e
lo usa]{.pt-matita}.

`````

`````{tab} Superiore

Lo strumento è il **sondaggio** (*probing*). Una sonda $p_\psi$ (un
classificatore addestrato a parte) riceve le attivazioni
$\mathbf{h}_t^{(\ell)}$ dello strato $\ell$ al passo $t$ e deve predire lo
stato di ciascuna delle 64 caselle (vuota, nera, bianca). Le sonde *lineari*
falliscono: il loro errore è fra il 20,4% e il 23,1% a seconda dello strato,
appena inferiore al 26,7-28,9% che si ottiene sondando una rete con pesi
casuali. Le sonde *non lineari*, realizzate con un MLP a uno strato nascosto,
arrivano invece all’1,7% di errore al settimo degli otto strati. Ne segue che
lo stato della partita si può ricostruire quasi per intero dalle attivazioni.

I dati sintetici sono però il caso più favorevole. Addestrato su partite di
campionato, poco più di centomila invece dei venti milioni generati da un
programma, lo stesso GPT propone una mossa illegale nel 5,17% dei casi, e le
sonde non lineari non scendono sotto il 9,4% di errore.

Una sonda, tuttavia, potrebbe leggere una correlazione priva di ruolo causale,
e per questo il passo decisivo è l’intervento. Si modificano le attivazioni con
una discesa di gradiente finché la sonda non vi legge una scacchiera
contraffatta; poi si lascia proseguire il calcolo e si osserva che la
distribuzione sulle mosse legali si adegua alla scacchiera modificata, e non
alla sequenza di input. [La rappresentazione, dunque, *guida* la
predizione]{.pt-matita}.

Neel Nanda e collaboratori (2023) {cite}`nanda2023emergent` hanno poi mostrato
che la rappresentazione è in realtà *lineare*, purché la si cerchi nel sistema
di riferimento giusto, che è relativo a chi muove: «mia/dell'avversario/vuota»
al posto di «nera/bianca/vuota». L’1,7% delle sonde non lineari, quindi, non
indicava che l'informazione fosse codificata in modo intricato: quelle sonde
stavano compensando una scelta di coordinate. Nel loro GPT la sonda lineare su
«mia/dell'avversario» arriva fino al 99,6% di accuratezza, contro circa il 75%
di quella su «nero/bianco», e intervenire lungo le direzioni che individua
cambia le mosse previste.

Il caso vale come avvertimento per ogni sondaggio, comprese le sonde di
V-JEPA: ciò che una sonda estrae dipende dalle coordinate in cui la si fa
guardare e da quanto la si lascia lavorare, e queste due scelte vanno
dichiarate insieme al risultato.

`````

Sulla domanda se gli LLM abbiano un world model esistono due letture, e nessuna
delle due ha prevalso. Secondo la prima, Othello-GPT dimostra che la sola
predizione del token successivo *può* far emergere una rappresentazione interna
dello stato del mondo: almeno in questo caso controllato, la caricatura del
modello che «rimescola frasi senza rappresentarsi nulla» è smentita dai fatti.

La seconda lettura osserva che un mondo di 64 caselle con regole fisse è
lontanissimo dal mondo fisico, e si appoggia a un secondo esperimento che
ridimensiona gli entusiasmi. Un gruppo guidato da Keyon Vafa
{cite}`vafa2024evaluating` ha addestrato una rete sui percorsi dei taxi di New
York. Le indicazioni che la rete fornisce, svolta per svolta, sono valide quasi
sempre. Se però dalle sue previsioni si ricostruisce la mappa che la rete ha in
testa, compaiono strade che non esistono e cavalcavia impossibili, e basta
imporre qualche deviazione perché la rete smetta di funzionare.

Le rappresentazioni che emergono in questo modo, quindi, possono essere
frammentarie: funzionano finché si resta nelle situazioni su cui la rete è
stata addestrata, e diventano fragili appena se ne esce. Un caso mai visto, ma
estratto dalla stessa distribuzione dei dati di addestramento, resta dentro la
distribuzione; un caso che se ne discosta si dice invece **fuori
distribuzione** (*out of distribution*).

La stessa prudenza si è già incontrata nella {doc}`sezione su tendenze e limiti
dei Transformer </Transformers/tendenzefuture>`, a proposito di allucinazioni e
comprensione: su che cosa i modelli capiscano, il dibattito scientifico è
tutt'altro che chiuso. Da una parte c'è chi, come LeCun, ritiene che serva
un'architettura progettata apposta per prevedere il mondo, la strada della
JEPA. Dall'altra c'è chi scommette che basterà far crescere le dimensioni dei
modelli di linguaggio e la quantità di dati perché al loro interno maturi un
modello del mondo. A sostegno porta le leggi di scala, secondo cui la loss
diminuisce in modo prevedibile al crescere del modello e dei dati
{cite}`kaplan2020scaling`.

## Dove i world model lavorano già

Mentre il dibattito continua, i world model sono già al lavoro. In robotica
V-JEPA 2, nella variante condizionata alle azioni descritta nella
{doc}`sezione sulla JEPA </WorldModels/jepa>`, usa le previsioni nello spazio
delle rappresentazioni per *pianificare*: prova mentalmente i comandi possibili
e sceglie quello che avvicina il braccio all'obiettivo. Lo
fa su bracci robotici collocati in laboratori i cui ambienti non compaiono nei
dati di addestramento.

Nella guida autonoma la difficoltà sta negli scenari rari, come il bambino che
sbuca fra due auto o il carico che cade da un camion. Raccogliere esempi di
questi scenari su strada è impraticabile, oltre che inaccettabile, mentre un
world model generativo può produrne in gran numero e senza rischi. Un esempio
pubblico è GAIA-1, presentato dalla società inglese Wayve nel settembre 2023:
il modello impara da video di guida, insieme al testo che li descrive e ai
comandi dell'auto, e genera scene nuove in cui si possono scegliere il
comportamento del veicolo e gli elementi della strada {cite}`hu2023gaia`.

Nei videogiochi e negli ambienti di addestramento, infine, il cerchio si
chiude: DeepMind presenta Genie 2 esplicitamente come un generatore di ambienti
illimitati in cui addestrare e valutare agenti. È il rimedio a un difetto
storico dell'apprendimento per rinforzo, in cui i programmi che imparano per
tentativi finiscono per conoscere a memoria i pochi ambienti disponibili,
invece di imparare ad adattarsi.

C'è poi una ragione strutturale per cui i video sono candidati naturali per
l'apprendimento auto-supervisionato su larga scala.

`````{tab} Elementare

Perché un modello impari dagli esempi, di solito qualcuno deve scrivere «gatto»
sotto la foto del gatto, tradurre la frase, assegnare il voto. I dati con le
etichette richiedono tutto questo lavoro, e da sempre sono il collo di
bottiglia dell'apprendimento. Il video non ne ha bisogno: è un giacimento
sterminato in cui la correzione è *gratis*. Vuoi sapere se il
modello ha previsto bene? Aspetta il fotogramma successivo: la risposta esatta
arriva da sola, trenta volte al secondo, centomila volte per ogni ora di
filmato. In più, ogni video è un piccolo esperimento di fisica già eseguito
(bicchieri che cadono, palle che rimbalzano, porte che sbattono), registrato
senza che nessuno lo abbia preparato.

Il testo, invece, non è infinito. Come spiega la {doc}`sezione su tendenze e
limiti dei Transformer </Transformers/tendenzefuture>`, più un modello è
grande, più testo richiede per essere addestrato bene. Le pagine scritte dagli
esseri umani sono in quantità limitata, e le raccolte prese dal web potrebbero
esaurirsi come fonte di testo di qualità. Il video, al contrario, è la più
grande riserva di esperienza del mondo non ancora sfruttata, ed è per questo
che tutti scavano proprio lì.

Il giacimento, però, ha due limiti. Un modello che cerca di prevedere ogni
puntino dello schermo dedica attenzione anche ai riflessi del pavimento, che su
ciò che sta succedendo non dicono nulla. Inoltre [indovinare il fotogramma
successivo in una scena vista mille volte non equivale ad aver capito perché le
cose cadono]{.pt-matita}: lo ricorda il bicchiere che si rovescia e trattiene
il succo anche quando è coricato a mezz'aria.

`````

`````{tab} Superiore

È la stessa logica auto-supervisionata che ha alimentato gli LLM, applicata a
una riserva di dati più grande di ordini di grandezza: il bersaglio
dell'addestramento è il dato stesso, spostato nel tempo. In formule, il
bersaglio è $\mathbf{x}_{t+1}$, oppure una sua rappresentazione
$\mathbf{s}_{t+1}$ nella scelta JEPA; la loss è una verosimiglianza o una
distanza predittiva; e non serve alcun annotatore. Se la lezione delle leggi di
scala {cite}`kaplan2020scaling` è che le prestazioni crescono con i dati e il
calcolo secondo regolarità prevedibili, i video sono il terreno naturale su cui
proseguire la curva quando il testo si esaurisce.

Restano però due incognite. La prima riguarda *dove* predire: lo spazio dei
pixel obbliga a modellare dettagli irrilevanti, mentre lo spazio latente
rischia il collasso e va regolarizzato. La seconda riguarda *che cosa* la
predizione garantisca, e su questa cominciano a esserci risultati sperimentali,
non soltanto annunci.

Kang e colleghi addestrano generatori video di dimensione crescente su un mondo
bidimensionale sintetico, governato da leggi note della meccanica, e misurano
se i video generati le rispettano. I regimi osservati sono tre. Dentro la
distribuzione d'addestramento la generalizzazione è quasi perfetta; nella
ricombinazione di fattori già visti, ma mai insieme, migliora in modo
misurabile con la scala; fuori dalla distribuzione non migliora. Il modello si
comporta come chi richiama il caso d'addestramento più simile invece di
applicare la legge, e dà più peso al colore di un oggetto che alla sua velocità
{cite}`kang2024far`.

Il banco di prova Physics-IQ, costruito su riprese reali di esperimenti di
meccanica, fluidi e ottica, trova lo stesso risultato sui generatori più noti:
il realismo visivo non predice la correttezza fisica
{cite}`motamed2025generative`. [Prevedere bene i fotogrammi tipici, dunque, non
equivale ad aver interiorizzato le leggi che li generano]{.pt-matita}.

`````

## Il filo del capitolo

Nel 1943 Kenneth Craik sostiene che un organismo dotato di un «modello in scala
ridotta» della realtà può provare le alternative nella propria testa e reagire
al futuro prima che arrivi. Nel 2018 Ha e Schmidhuber mostrano un agente che si
allena dentro il proprio sogno e torna nel gioco vero più bravo di prima; i
Dreamer, in seguito, fanno di quel sogno un metodo generale. Le JEPA conservano
l'idea di prevedere, ma spostano la previsione nello spazio delle
rappresentazioni e lasciano cadere i dettagli che non contano. LeCun le ha
formulate nel linguaggio del {doc}`capitolo sui modelli a energia
</ModelliEnergia/overview>`: in quel linguaggio ogni coppia di presente e
futuro riceve un voto di compatibilità. Nelle reti neurali la tradizione dei
modelli a energia parte dal lavoro di Hopfield del 1982.

L'inferenza attiva tratta percepire, agire e imparare come tre modi di tenere
bassa la stessa quantità, e scrive ciò che si desidera dentro il modello,
invece che in un premio a parte. Infine Sora e Genie fanno della previsione uno
spettacolo, generando fotogrammi interi di futuro. Il filo che attraversa
questi ottant'anni è uno solo: [in questa tradizione di ricerca l'intelligenza
è la capacità di prevedere, e di usare le previsioni per agire]{.pt-matita}.

Ai simulatori attuali manca ancora, anzitutto, la **composizionalità**, cioè la
capacità di ricombinare elementi noti in modi nuovi. Sanno muoversi *fra* le
scene che hanno visto, mescolandole e passando gradualmente dall'una all'altra,
e in termini tecnici si dice che le **interpolano**. La capacità di ricombinare
migliora con la scala, ma è ancora imperfetta. Restano invece fuori portata le
situazioni inedite, estranee al loro repertorio, nelle quali le menti
biologiche eccellono.

Manca poi la causalità: prevedere ciò che *segue* un evento non equivale a
capire ciò che lo *provoca*. Un bambino esplora questa differenza rovesciando
bicchieri di proposito: vedere due cose che si presentano sempre insieme è
diverso dall'intervenire su una delle due per vedere che cosa accade all'altra.
Nei modelli questa distinzione è ancora poco marcata.

Manca, infine, la pianificazione a lungo orizzonte: l'errore dei modelli si
accumula passo dopo passo. È lo stesso difetto incontrato nella {doc}`sezione
sui mondi in miniatura </WorldModels/mondi-in-miniatura>`, dove l'agente si
allenava dentro una copia imprecisa del gioco: il *model bias*, l'errore
sistematico del modello.

I sogni dentro cui si riesce ancora a pianificare, infatti, sono brevi: una
quindicina di passi immaginati per i Dreamer, gli eredi del sogno di Ha e
Schmidhuber, e un passo solo per il world model che guida il braccio robotico.
I minuti di cui si parla per i simulatori generativi misurano un'altra cosa: la
durata di un video da *guardare*, e non quella di un piano da eseguire.

Nessuna di queste lacune giustifica il catastrofismo («è tutto un trucco») né
il trionfalismo («è fatta, questione di mesi»): indicano piuttosto un lavoro
ancora aperto. Le date mostrano quanto spesso un'idea preceda di decenni lo
strumento che la rende utilizzabile: il modello in scala ridotta di Craik è del
1943, l'agente che si allena nel proprio sogno è del 2018, e Hopfield ha
ricevuto il Nobel per la fisica nel 2024 per la rete del 1982 che porta il suo
nome.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Nel 2024 OpenAI presenta i propri generatori di video come «simulatori di
  mondo» {cite}`brooks2024video`, ma è lo stesso documento a mostrare dove
  l'illusione cede: il bicchiere che si rovescia e trattiene il succo anche
  coricato a mezz'aria. Copiare bene un fenomeno e possederne il meccanismo
  restano due cose diverse, come mostrano i pittori fiamminghi, che rendevano
  la luce nel vetro quasi due secoli prima che qualcuno scrivesse la legge
  della rifrazione.
- Genie {cite}`bruce2024genie` genera videogiochi senza avere un motore di
  gioco: ha guardato trentamila ore di partite giocate da altri e, senza che
  nessuno gli dicesse quali tasti premevano i giocatori, si è costruito un
  joystick a otto pulsanti. Le versioni successive (dicembre 2024 e
  agosto 2025) fanno lo stesso in tre dimensioni e in tempo reale, ma restano
  dimostrazioni scelte da chi le pubblica, non prodotti.
- Othello-GPT è l'esempio più istruttivo: una rete che ha soltanto «ascoltato»
  radiocronache di partite si è costruita in testa una scacchiera. La prova si
  svolge in due passi, e il secondo è quello decisivo. Nel primo un lettore del
  pensiero indovina dove sono le pedine guardando l'attività interna della
  rete: un lettore semplice sbaglia una casella su cinque se chiede «bianca o
  nera», molto meno se chiede «mia o dell'avversario», e uno con un passaggio
  di calcolo in più ne sbaglia meno di 2 su 100. Nel secondo, il test del falso
  ricordo, gli sperimentatori fanno cambiare colore a una pedina *nella mente*
  della rete, e le mosse cambiano di conseguenza. La rete, quindi, non ripete a
  pappagallo: dentro di sé ha un piccolo mondo, e lo usa.
- Un'altra rete, però, addestrata sui percorsi dei taxi di New York, dà
  indicazioni quasi sempre giuste e ha in testa una mappa piena di strade che
  non esistono. Un modello del mondo, dunque, può nascere da solo; quanto sia
  coerente e quanto resista fuori dai casi su cui si è allenato è la vera
  questione del dibattito, che resta aperto.
- Intanto questi modelli sono già al lavoro: robot che pianificano immaginando,
  scenari rari generati per addestrare le auto a guida autonoma, ambienti
  illimitati in cui allenare programmi che imparano.
- Tutti scavano nei video perché sono il grande giacimento non ancora sfruttato
  in cui la correzione è gratis: per sapere se il modello ha previsto bene
  basta aspettare il fotogramma successivo.
- Da Craik (1943) ai simulatori video, la stessa idea attraversa tutta questa
  tradizione: l'intelligenza come capacità di prevedere. Mancano ancora la
  capacità di ricombinare gli elementi noti in situazioni inedite, quella di
  distinguere che cosa *provoca* che cosa, e quella di immaginare lontano. Il
  lavoro è ancora aperto, e un verdetto sarebbe prematuro.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Nel 2024 OpenAI presenta i modelli di generazione video come «simulatori di
  mondo» {cite}`brooks2024video`, ma nello stesso rapporto ne documenta i
  limiti, a cominciare da una fisica sbagliata nelle interazioni di base (il
  bicchiere che si rovescia, trattiene il liquido anche coricato e non si
  rompe). Il rapporto è un documento aziendale con dimostrazioni selezionate,
  non un articolo sottoposto a revisione. Imitare le apparenze non equivale a
  possedere il meccanismo.
- Genie {cite}`bruce2024genie` genera *ambienti interattivi* a partire da
  30.000 ore di video di videogiochi a piattaforme, privi di etichette. Combina
  un modulo che ricava da solo 8 azioni latenti (un VQ-VAE, il cui codebook di
  8 voci fa da collo di bottiglia) e un modello di dinamica di tipo MaskGIT,
  che opera sui token del tokenizer video e non sui pixel. GameNGen,
  all'opposto, simula un solo gioco con azioni osservate. Genie 2, del dicembre
  2024, e Genie 3, dell'agosto 2025, estendono l'approccio a mondi 3D in tempo
  reale, ma sono annunci via blog con dimostrazioni selezionate, non ancora
  prodotti.
- In Othello-GPT {cite}`li2023emergent` un GPT addestrato soltanto su sequenze
  di mosse sviluppa una rappresentazione interna della scacchiera. La
  rappresentazione si legge con sonde (1,7% di errore con sonde non lineari sui
  dati sintetici, 9,4% sulle partite di campionato) ed è *causalmente*
  efficace: intervenire sulle attivazioni cambia le mosse. In seguito si è
  visto che è lineare nel sistema di riferimento «mia/dell'avversario»
  {cite}`nanda2023emergent`, e questo ricorda quanto il sondaggio dipenda dalle
  coordinate scelte.
- Dalla sola predizione, dunque, qualche world model emerge; la vera questione
  è quanto sia coerente e generale. I taxi di Manhattan
  {cite}`vafa2024evaluating` mostrano il caso opposto: accuratezza locale
  altissima, mappa implicita incoerente e crollo delle prestazioni appena si
  esce dalla distribuzione d'addestramento.
- Le applicazioni già operative comprendono la pianificazione robotica con
  V-JEPA 2-AC, la generazione di scenari rari per la guida autonoma e quella di
  ambienti illimitati per addestrare agenti.
- I video sono i candidati naturali per l'auto-supervisione su larga scala: i
  dati sono sterminati, e il bersaglio è il fotogramma successivo (o una sua
  rappresentazione, nella scelta JEPA). Kang e colleghi misurano che cosa la
  predizione garantisca: una generalizzazione quasi perfetta dentro la
  distribuzione, migliorabile con la scala nelle ricombinazioni, assente fuori.
- Da Craik (1943) ai simulatori video, la tradizione dei world model concepisce
  l'intelligenza come capacità di prevedere. Mancano ancora composizionalità,
  causalità e pianificazione a lungo orizzonte: il lavoro è aperto, e un
  verdetto sarebbe prematuro.
```

`````

Un modello del mondo può nascere dalla sola previsione e restare incoerente in
punti che nessuno ha messo alla prova, e per accorgersene bisogna interrogarlo
fuori dai casi su cui è stato addestrato. Lo mostra la mappa dei taxi: la rete
doveva ricostruire, a forza di previsioni, quali strade fossero collegate fra
loro, e il risultato è sbagliato. Per i generatori di video la domanda resta
aperta, ma si può dire con precisione come siano fatti: come si
comprime un minuto di immagini, come un meccanismo di attenzione considera
insieme lo spazio e il tempo, come si genera il fotogramma che risponde al
tasto appena premuto. Lo spiega il {doc}`capitolo sulla generazione di video
</GenerazioneVideo/overview>`, che riparte da Genie per descrivere il
meccanismo del tempo reale.
