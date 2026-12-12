---
titolo_ricerca: "Ricerca e pianificazione quando il mondo non si conosce"
descrizione: "Le tre ipotesi nascoste della ricerca classica: una valutazione
  scrivibile, un test di arrivo e un modello del mondo, e che cosa accade se ne
  manca una."
---
# Le tre cose date per scontate

La ricerca vista finora si fonda su tre ipotesi che nessuno ha mai enunciato,
perché sembravano ovvie. Due erano già contenute nella {doc}`definizione di
problema di ricerca </Ricerca/overview>`; la terza è comparsa con l’euristica di
A\* e con la valutazione delle posizioni nei giochi. Vediamole una per una.

La prima ipotesi è che la funzione di transizione si possa interrogare quante
volte si vuole. Prima di muovere, il programma prova mille mosse e per ciascuna
sa dove porta, a costo nullo e senza conseguenze: sposta la torre, guarda la
posizione che ne risulta e rimette la torre dov’era. La seconda ipotesi è che
esista un test di arrivo, cioè un controllo che risponde soltanto sì o no, come
quello che verifica se le tessere sono in ordine, se il re ha subito scacco
matto o se si è raggiunto l’incrocio giusto.

La terza ipotesi è che si sappia scrivere una valutazione, cioè assegnare a una
posizione intermedia un numero sensato, anche se non esatto. Nei giochi questo
numero dice quale dei due giocatori sta meglio e si chiama funzione di
valutazione; nella ricerca di un percorso stima quanto manca alla meta e si
chiama euristica. [Funzione di valutazione ed euristica sono la stessa idea
applicata a due usi diversi: un giudizio approssimato al posto di un calcolo
esatto]{.pt-matita}.

Togliamo le tre ipotesi una alla volta, a partire da quella che manca più
facilmente: prima la valutazione, poi il test di arrivo e per ultima la
funzione di transizione, la cui assenza fa cadere tutto il resto e porta al
reinforcement learning, cioè all’apprendimento per rinforzo.

## Quando la valutazione non si sa scrivere

La valutazione è la prima ipotesi a cadere, e il gioco che lo ha mostrato è il
Go: le sue difficoltà si capiscono meglio a confronto con gli scacchi.

Agli scacchi la valutazione si sa scrivere a mano: si contano i pezzi di
ciascun giocatore, ognuno con il suo valore, si guarda se il re è al riparo e
come sono disposti i pedoni, e si sommano questi termini, ciascuno moltiplicato
per il proprio peso. Una valutazione di questo tipo funziona. Nel 1997 Deep
Blue, un computer che la univa alla ricerca alfa-beta ed esaminava più di
cento milioni di posizioni al secondo, affrontò Garri Kasparov, allora il
giocatore più forte del mondo, e vinse l’incontro di sei partite per tre punti
e mezzo a due e mezzo. Il punteggio corrisponde a due vittorie, una sconfitta
e tre patte, perché ogni patta vale mezzo punto a ciascun giocatore
{cite}`russell2020artificial`.

Il Go, poco diffuso in Italia, ha regole molto diverse. Si gioca su una griglia
grande, di diciannove righe per diciannove, e i pezzi sono pietre tutte uguali,
bianche e nere, che si posano sugli incroci e da lì non si spostano più. Non ci
sono re, torri o alfieri: conta soltanto il disegno che le pietre formano sulla
griglia, e vince chi alla fine della partita ha circondato più territorio.

Nel Go la valutazione non si sa scrivere. Le pietre sono tutte uguali, quindi
non ci sono pezzi di valore diverso da contare come agli scacchi: il valore di
una pietra dipende da come sono disposte le pietre vicine e le vicine di
queste, cioè da un disegno che può occupare mezza griglia. I giocatori
riconoscono una posizione forte a colpo d’occhio, ma nonostante decenni di
tentativi nessuno è riuscito a scrivere a mano una regola che permetta a un
programma di riconoscerla.

[Senza la valutazione, quindi, il procedimento di minimax e potatura si
blocca]{.pt-matita}: l’algoritmo esplora le mosse in avanti fino alla
profondità a cui deve fermarsi, e lì non ha nessun numero con cui giudicare le
posizioni raggiunte.

Il metodo che ha permesso ai programmi di superare questo blocco nel Go si
chiama **ricerca ad albero Monte Carlo** (*Monte Carlo tree search*, abbreviata
in MCTS): al posto della valutazione scritta a mano usa una stima ottenuta per
campionamento.

`````{tab} Elementare

Se non sai giudicare una posizione, puoi fare a meno di giudicarla: da quella
posizione giochi la partita fino in fondo scegliendo le mosse a caso, e guardi
come finisce. Poi ripeti la stessa prova mille volte. Alla fine non hai un
giudizio ma un conteggio: partendo da questa posizione e giocando a caso, ad
esempio, hai vinto seicentotrenta partite su mille.

Le mosse sono a caso, ma con un divieto: non si posa mai una pietra in un
incrocio vuoto circondato da ogni lato da pietre proprie. Nessun giocatore lo
farebbe, perché riempirebbe con le proprie mani il territorio che stava
difendendo. Senza questo divieto le partite a caso rischiano di non finire mai,
e mille partite che non finiscono non danno nessun conteggio.

L’idea sembra assurda, perché nessuna di quelle mille partite somiglia a una
partita vera: sono fatte di mosse a caso, giocate malissimo da entrambi i
giocatori. Eppure, se una posizione è buona per te, tende a restare buona anche
quando tutti e due giocate a caso, perché quel vantaggio non dipende dalla tua
bravura.

Il conteggio, quindi, non dice come andrebbe la partita vera, ma quanto la
posizione è *comoda*; e nel Go questa informazione è già un buon punto di
partenza per scegliere una mossa. Nei programmi reali, poi, le mosse si
scelgono ancora a caso, ma non del tutto: il programma estrae più spesso quelle
che farebbe un giocatore.

Il numero di partite che puoi giocare è limitato, e le partite servono a
scegliere fra le mosse possibili in questo momento: mille partite per ciascuna
mossa sarebbero troppe. Allora ne giochi qualcuna per ogni mossa, guardi quali
mosse portano più vittorie e dedichi a quelle la maggior parte delle partite
successive. Qualche partita, però, la tieni per le mosse provate poco, perché
tre partite andate male possono essere dovute alla sfortuna.

Ogni volta, una stessa regola decide su quale mossa giocare la partita
successiva. Per ogni mossa prendi la frazione di vittorie ottenuta finora e le
aggiungi un premio, grande per le mosse provate poco e sempre più piccolo a
ogni nuova prova; la partita successiva va alla mossa con il totale più alto.

Lo stesso schema si ripete poi sulle risposte che l’avversario potrebbe dare
alla mossa scelta dalla regola. In questo modo, un pezzo alla volta, cresce un
albero di mosse e di risposte, fitto dalla parte che conta e quasi vuoto
altrove, e ogni nuova partita a caso comincia dal fondo del ramo già esplorato
invece che dalla posizione attuale.

Il metodo ha però un limite serio: funziona nei giochi in cui una posizione
buona resta buona anche se la si gioca male. In altri giochi esiste una sola
continuazione che salva, e tutte le altre perdono; lì le partite a caso danno
sempre lo stesso verdetto, «si perde», e non distinguono più una posizione
dall’altra. Agli scacchi, ad esempio, il solo gioco a caso non funziona bene, e
infatti lì i programmi hanno vinto per un’altra strada, quella di Deep Blue.

`````

`````{tab} Superiore

Quando la valutazione statica $\mathrm{ev}(s)$ non si sa scrivere, la si
sostituisce con una stima campionaria: da $s$ si simulano $N$ partite fino alla
fine, scegliendo le mosse con una politica rapida, e la frazione di vittorie
ottenute si usa come stima del valore. La politica più semplice è la
distribuzione uniforme sulle mosse legali, con un’eccezione: nel Go non si
riempie mai un proprio **occhio** (*eye*), cioè un incrocio vuoto circondato da
pietre proprie, perché altrimenti le partite a caso rischiano di non finire.

In generale, si chiama **metodo Monte Carlo** ogni procedimento che, per
stimare una quantità che non si sa calcolare, estrae campioni a caso e ne fa
la media. L’idea ricorre in campi diversi: negli alberi di gioco, come in
questo caso; nel reinforcement learning, per stimare il valore di uno stato
dalle partite giocate; nei modelli generativi, per stimare integrali che non
hanno forma chiusa.

La politica uniforme, tuttavia, risponde alla domanda «qual è la mossa migliore
se entrambi i giocatori giocano a caso?», che coincide con la domanda vera
soltanto nei giochi semplici. Per questo motivo, nei programmi reali la politica
di simulazione assegna alle mosse pesi ricavati dalla conoscenza del gioco (nel
Go, gli schemi locali), oppure viene appresa {cite}`russell2020artificial`.

Resta da stabilire come distribuire le simulazioni disponibili fra i figli
della radice. Si tratta dello stesso dilemma fra esplorare e sfruttare che si
pone nei {doc}`bandit a più braccia </ReinforcementLearning/banditi>`: si
assegnano più simulazioni alle mosse che finora hanno dato i risultati
migliori, senza smettere di provare quelle di cui si sa poco, e una regola
esplicita quantifica quanto continuare a provarle.

L’idea di valutare una posizione giocando partite a caso è più antica della
ricerca ad albero Monte Carlo, che è del 2006: per i giochi in generale la
propose Bruce Abramson alla fine degli anni Ottanta
{cite}`abramson1990expected`, e nel Go il primo ad applicarla fu Bernd Brügmann
{cite}`brugmann1993monte`. Nel 1993 il programma di Brügmann, che del gioco
non conosceva nulla oltre alle regole, aveva raggiunto sulla griglia di nove per
nove la forza di un principiante.

L’unione delle simulazioni casuali con l’albero di ricerca arrivò più tardi, in
due passi. Il primo si deve a Rémi Coulom {cite}`coulom2006efficient`, che fra
i propri riferimenti cita Brügmann: un albero che cresce una simulazione dopo
l’altra, con un modo di propagare i valori verso la radice che, man mano che
le simulazioni aumentano, passa gradualmente dalla media al minimax. Il
secondo è il criterio che decide dove eseguire la simulazione successiva, cioè
la regola UCB1 dei bandit applicata a ogni nodo dell’albero, che prende il nome
di **UCT** {cite}`kocsis2006bandit`:

$$
a^\star = \arg\max_a \left[\, Q(s,a) + c \sqrt{\frac{\ln N(s)}{N(s,a)}}
\,\right],
$$

dove $Q(s,a)$ è la frazione di vittorie ottenuta finora passando per la mossa
$a$, $N(s)$ è il numero di visite al nodo, $N(s,a)$ il numero di visite al
figlio e $c > 0$ il peso dell’esplorazione. Il secondo termine è grande per le
mosse provate poco e diminuisce man mano che le si prova. Ogni iterazione
scende nell’albero applicando questa regola (**selezione**), aggiunge un nodo
(**espansione**), gioca da quel nodo una partita con la politica rapida
(**simulazione**) e aggiorna $N$ e $Q$ lungo il cammino percorso
(**propagazione all’indietro**).

È UCT a dare al metodo le sue garanzie, che valgono sotto ipotesi precise. Per
un orizzonte finito $D$, con ricompense in $[0,1]$ e il termine di esplorazione
moltiplicato per $D$, la distorsione della stima alla radice decresce come
$O(\ln n / n)$ nel numero $n$ di simulazioni, e la probabilità di scegliere una
mossa sbagliata tende a zero con velocità polinomiale. Le costanti, però,
dipendono dalla profondità dell’albero, e su alberi costruiti appositamente il
tempo necessario perché la garanzia cominci a valere è proibitivo
{cite}`coquelin2007bandit`. Inoltre, con la costante fissa che i programmi usano
in pratica, il teorema non si applica alla lettera.

Il metodo ha anche un limite intrinseco: la stima campionaria è tanto più
informativa quanto più il valore di una posizione è robusto rispetto alla
qualità del gioco. Di conseguenza, nei domini in cui il valore dipende da una
singola linea di gioco forzata, le simulazioni casuali producono una stima
sistematicamente sbagliata, e aumentarne il numero non la corregge.

`````

Il nome del metodo si spiega in due parti. «Monte Carlo» è il termine con cui
da ottant’anni i matematici indicano i procedimenti che stimano per
campionamento casuale una quantità che non si sa calcolare, e
{doc}`la sezione sui metodi Monte Carlo </ReinforcementLearning/monte-carlo>`
racconta da dove viene. L’albero è quello che cresce soprattutto lungo le mosse
che danno i risultati migliori.
La {doc}`sezione su MCTS e AlphaGo </DeepReinforcementLearning/mcts-alphago>`
costruisce il metodo per intero e mostra come una rete neurale e una ricerca ad
albero si aiutino a vicenda.

Con questo metodo il Go, che aveva resistito alla ricerca classica per più di
trent’anni, ha cominciato a cedere ai programmi.

La ricerca ad albero Monte Carlo, però, non è l’unica risposta: una valutazione
che non si sa scrivere a mano si può anche imparare dai risultati delle partite.
Lo faceva già il programma di dama di Samuel con cui si apre il
{doc}`capitolo sul machine learning </MachineLearning/overview>`; lo fa la rete
di valore di AlphaGo, che affianca la ricerca ad albero; e lo fanno oggi i
programmi di scacchi più forti, che hanno sostituito la valutazione scritta a
mano con una piccola rete neurale. In questi programmi la ricerca e
l’apprendimento si combinano.

## Quando manca il test di arrivo

La mancanza del test di arrivo si nota meno di quella della valutazione, e per
questo è più insidiosa.

In tutti i problemi visti finora c’era un test che diceva «sei arrivato». Prova
però a scriverlo per un problema come «trova una buona assegnazione dei turni
al personale». Un test si può scrivere, ma non serve: dice soltanto se
un’assegnazione è realizzabile (nessuno è di turno due volte nello stesso
momento), e le assegnazioni realizzabili sono milioni, quasi tutte pessime. Un
test per *buona*, invece, non si può scrivere, perché ci sono soluzioni
migliori e peggiori ma nessun punto in cui si possa dire di aver finito.

Il problema diventa allora di ottimizzazione. Ogni stato è già una soluzione
completa e ha un valore, mentre il cammino con cui lo si raggiunge non
interessa; la ricerca passa da una soluzione a una soluzione vicina che vale di
più. Questo modo di procedere si chiama **ricerca locale** (*local search*)
e non ha un punto d’arrivo: si ferma quando il tempo a disposizione è finito,
oppure quando non trova più miglioramenti.

`````{tab} Elementare

Tutti abbiamo sistemato almeno una volta i mobili di una stanza. In questo
lavoro non esiste una disposizione «giusta» che, una volta raggiunta, ti dica
che hai finito: c’è soltanto la disposizione che hai davanti, e quanto ti piace.

Allora provi, uno per uno, tutti gli spostamenti di un solo mobile: il divano
contro l’altra parete, la libreria vicino alla finestra, il tavolo al centro.
Fra tutti tieni quello che rende la stanza migliore, e da lì ricominci. Vai
avanti così finché nessuno spostamento di un solo mobile migliora più la
stanza, e a quel punto ti fermi.

[Non è detto, però, che la stanza a cui arrivi sia la più bella
possibile]{.pt-matita}. Spostando insieme il divano e il tavolo, magari,
otterresti una stanza molto migliore, ma spostando un mobile alla volta non ci
arrivi: qualunque dei due sposti per primo, la stanza peggiora, e quello
spostamento non lo tieni.
A volte, poi, ti fermi per un’altra ragione: tutti gli spostamenti lasciano la
stanza com’è, e non sai più da che parte andare. Il rimedio più semplice è
ricominciare da una stanza sistemata in un altro modo e, fra le stanze
ottenute, tenere la migliore.

Un rimedio più raffinato consiste nell’accettare ogni tanto un peggioramento.
Invece di provare tutti gli spostamenti, ne provi uno scelto a caso: se la
stanza migliora lo tieni sempre, se peggiora lo tieni soltanto qualche volta, e
più volentieri se peggiora di poco.

All’inizio, quando hai ancora voglia di sperimentare, tieni parecchi
peggioramenti, perché un passo indietro può aprire la strada a una stanza
migliore; poi ne tieni sempre meno, e alla fine soltanto gli spostamenti che
migliorano. Se la tua voglia di sperimentare cala abbastanza lentamente, prima
o poi trovi la stanza migliore in assoluto; ma dovrebbe calare così lentamente
che in pratica nessuno aspetta tanto.

In nessun caso, però, smetti perché sai di avere trovato la stanza più bella
possibile: smetti perché nessuno spostamento la migliora più, o perché è ora
di cena.

`````

`````{tab} Superiore

Quando il test di arrivo manca perché si cerca lo stato *migliore*, e non uno
stato qualunque, il problema consiste nel massimizzare una funzione obiettivo
$f : \mathcal{S} \to \mathbb{R}$, o nel minimizzare un costo
{cite}`russell2020artificial`. Gli algoritmi di ricerca locale conservano un
solo stato, lo confrontano con i suoi vicini $\mathcal{N}(s)$, cioè con gli
stati che distano da esso una sola modifica, e si spostano su uno di essi. In
particolare, la **salita** (*hill climbing*) passa al vicino migliore,

$$
s \leftarrow \arg\max_{s' \in \mathcal{N}(s)} f(s'),
$$

e [si ferma quando nessun vicino è migliore dello stato corrente, cioè in un
massimo locale, che può valere molto meno del massimo globale]{.pt-matita}. Si
ferma anche sui plateau, dove tutti i vicini hanno lo stesso valore, e avanza a
fatica lungo le creste. Il rimedio più semplice consiste nel ripartire da stati
iniziali scelti a caso e nel tenere il migliore dei risultati, una strategia
nota come *random restart*. Con abbastanza ripartenze, su uno spazio finito, la
salita trova l’ottimo con probabilità che tende a uno.

La **ricottura simulata** (*simulated annealing*) procede in un altro modo:
sceglie a caso un vicino $s'$ e lo accetta sempre se è migliore dello stato
corrente; se è peggiore, cioè se $\Delta f = f(s') - f(s) < 0$, lo accetta con
probabilità

$$
P(\text{accetta}) = e^{\Delta f / T},
$$

dove la **temperatura** $T > 0$ diminuisce nel tempo secondo un programma di
raffreddamento (*cooling schedule*) fissato in anticipo
{cite}`kirkpatrick1983optimization`.

A temperatura alta l’algoritmo accetta spesso i peggioramenti, a temperatura
bassa quasi mai, e accetta quelli piccoli con probabilità maggiore di quelli
grandi; per $T \to 0$ si riduce a una salita che sceglie i vicini a caso e non
accetta peggioramenti. Se $T$ diminuisce abbastanza lentamente, la probabilità
si concentra sui massimi globali, che l’algoritmo trova con probabilità che
tende a uno; la lentezza richiesta, tuttavia, rende questa garanzia di scarso
aiuto in pratica {cite}`russell2020artificial`.

Gli algoritmi di questa famiglia hanno in comune l’assenza di un certificato di
ottimalità, salvo in casi particolari come i problemi convessi: la ricerca si
arresta quando il calcolo a disposizione è esaurito o quando i miglioramenti
cessano.

`````

La ricerca locale si ritrova anche altrove. Ad esempio, la discesa del
gradiente dei {doc}`richiami di matematica
</Matematica/analisi-ottimizzazione>`, il metodo con cui una rete neurale
impara, è la stessa ricerca svolta in uno spazio continuo: si parte da una
configurazione qualunque, si individua la direzione in cui il costo diminuisce
più rapidamente, ci si sposta di un passo in quella direzione, e nessuno
dichiara mai di essere arrivato. Più avanti, nei
sistemi multi-agente, lo {doc}`sciame di particelle
</SistemiMultiAgente/sciami-e-simulazioni>` applica la stessa idea a molti punti
di ricerca che si muovono insieme e si scambiano i risultati trovati, senza che
nessuno li coordini.

## Quando manca il modello del mondo

Il modello del mondo, cioè la funzione di transizione che si può interrogare a
piacere, è la più forte delle tre ipotesi, e toglierla porta al reinforcement
learning.

`````{tab} Elementare

Ti siedi a un tavolo davanti a un gioco che non hai mai visto, e nessuno ti dà
il regolamento. Non puoi provare una mossa a mente, perché non sai dove porta:
puoi soltanto farla e guardare che cosa succede. Se la mossa era disastrosa, il
disastro resta, e non c’è modo di rimettere la torre dov’era.

[Di colpo cade tutto il procedimento di ricerca usato fin qui]{.pt-matita}. Non
c’è un albero da esplorare, perché per costruirlo bisognerebbe sapere dove
portano le mosse; non c’è potatura, perché non ci sono rami da tagliare; e non
c’è nemmeno il modo di guardare avanti di un passo.

All’inizio resta una sola possibilità: provare, vedere com’è andata e
ricordarlo. Chi ha fatto una certa mossa mille volte in situazioni simili sa,
pur senza conoscere le regole, che di solito va a finire bene. Al posto di una
mappa del gioco, ha la propria esperienza.

Dopo abbastanza partite, però, il regolamento comincia a intravedersi: se ogni
volta che fai una certa cosa ne succede un’altra, hai ricavato una regola tua.
A quel punto puoi tornare a provare le mosse a mente, come facevi prima, ma
usando un regolamento indovinato al posto di quello vero. Per una mossa o due il
procedimento funziona bene; se invece ne concateni dieci, ogni piccolo errore
del tuo regolamento si somma a quelli precedenti, e il finale che immagini ha
ormai poco a che fare con la partita vera.

Il gioco al tavolo può essere ancora più ostile. Se ci sono dei dadi, la stessa
mossa porta ogni volta in una posizione diversa, e puoi soltanto pesare i
possibili esiti con le loro probabilità. Se le carte dell’avversario sono
coperte, non sai nemmeno con precisione in quale situazione ti trovi, e devi
tenere conto di tutte le mani che potrebbe avere; l’avversario, d’altra parte,
sa che non vedi le sue carte, e può bluffare.

Contro chi bluffa non basta giocare come se si vedessero le sue carte: serve un
modo di giocare che l’avversario non riesca a indovinare, e che ogni tanto
bluffi a sua volta.

`````

`````{tab} Superiore

Formalmente, $\mathrm{ris}(s,a)$ e $c(s,a,s')$ non sono più disponibili: la
funzione di transizione e la funzione di costo esistono, ma non si possono
interrogare se non eseguendo l’azione e osservandone l’esito. È la
condizione del reinforcement learning, e la differenza operativa rispetto alla
ricerca è qualitativa: [la ricerca impiega calcolo per esaminare futuri
immaginati, il reinforcement learning impiega esperienza per stimare valori da
futuri accaduti]{.pt-matita}.

Ricerca e reinforcement learning, tuttavia, non si escludono a vicenda, come
mostrano diverse famiglie di metodi. Se il modello manca ma lo si può imparare,
si torna alla ricerca in avanti, usando il modello appreso al posto di quello
vero: è la {doc}`famiglia dei metodi basati su modello
</DeepReinforcementLearning/model-based>`, con il rischio che gli errori del
modello si accumulino lungo i rami immaginati. Se una rete suggerisce quali
mosse esaminare, la ricerca smette di essere cieca e diventa quella di AlphaGo e
dei suoi successori {cite}`silver2016mastering`. Se infine il modello non c’è
affatto, restano i metodi senza modello del reinforcement learning.

C’è poi un punto di contatto anche fuori dai giochi: impiegare calcolo al
momento della risposta invece che durante l’addestramento (*test-time compute*)
è una forma di ricerca. La {doc}`sezione sul post-addestramento
</Transformers/post-training>` la tratta per i modelli di linguaggio che
scrivono una lunga catena di pensiero (*chain-of-thought*) prima di rispondere.

Le ipotesi implicite della ricerca classica, inoltre, sono più di tre, e
due di esse cadono già nei giochi. Se l’esito di un’azione non è certo, come
quando si lancia il dado nel backgammon, la transizione diventa una
distribuzione $P(s' \mid s, a)$ e il minimax diventa l’expectiminimax della
{doc}`sezione sui giochi </Ricerca/giocare-contro-qualcuno>`, con i nodi di
caso che calcolano una media.

Se lo stato non è del tutto osservabile, come quando le carte sono coperte,
l’agente conosce soltanto una distribuzione di probabilità sugli stati
possibili, il **belief state**, e il problema è un POMDP, come nella
{doc}`sezione sugli MDP </ReinforcementLearning/mdp-valore>`. In questo caso
non basta più calcolare il minimax per ciascuna disposizione possibile delle
carte e farne la media. Questo procedimento, detto media sull’onniscienza
(*averaging over clairvoyance*), suppone infatti che dopo la prossima mossa
ogni giocatore veda tutte le carte; per questo non sceglie mai una mossa allo
scopo di raccogliere informazione, né bluffa mai {cite}`russell2020artificial`.

Serve invece una strategia di equilibrio. I programmi che hanno battuto i
professionisti di poker la calcolano su una versione astratta del gioco,
minimizzando il rimpianto controfattuale (*counterfactual regret*)
{cite}`zinkevich2008regret`: così fa Libratus, nel poker a due giocatori
{cite}`brown2018superhuman`. Pluribus, che gioca a sei
{cite}`brown2019superhuman`, usa lo stesso calcolo, ma senza la garanzia di
equilibrio, che con più di due giocatori viene meno.

`````

Considerati insieme, i tre casi mostrano che ogni ipotesi tolta dà origine a
una famiglia di metodi, e spesso a più di una. Senza una valutazione scritta a
mano, la si stima per campionamento, come nella ricerca ad albero Monte Carlo,
oppure la si impara dalle partite, come faceva Samuel e come fanno le reti di
valore. Senza il test di arrivo il problema diventa di ottimizzazione, cioè si
cerca di migliorare una soluzione senza mai arrivare a una meta, con la ricerca
locale o con la discesa del gradiente. Senza un modello da interrogare si entra
nel reinforcement learning, oppure si impara un modello e si esegue la ricerca
al suo interno.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Tutta la ricerca in avanti si fonda su tre ipotesi: che le regole del mondo
  si possano interrogare quante volte si vuole, per provare le mosse a mente;
  che si sappia riconoscere con un test quando si è arrivati; e che a una
  posizione intermedia si sappia dare un voto, cioè una valutazione.
- Se manca il voto (è il caso del Go, dove nessuno è riuscito a scriverlo a
  mano), lo si sostituisce con un conteggio: dalla posizione da giudicare giochi
  mille partite a caso e guardi quante ne vinci. Le partite non si dividono in
  parti uguali fra le mosse candidate: la maggior parte va a quelle che stanno
  dando più vittorie, e qualcuna resta sempre per quelle provate poco. Il metodo
  funziona nei giochi in cui una posizione comoda resta comoda anche giocando
  male, e non funziona dove esiste una sola continuazione che salva. Il voto
  si può anche imparare dalle partite giocate.
- Se manca l’arrivo, la ricerca smette di cercare una strada e si limita a
  migliorare la soluzione che ha, come quando si sistemano i mobili in una
  stanza: procedendo un passo alla volta ci si può fermare in una sistemazione
  che non è la migliore, e accettando ogni tanto un peggioramento se ne può
  uscire. Ci si ferma quando scade il tempo.
- Se mancano le regole da interrogare, all’inizio cade tutto: non c’è albero,
  non c’è potatura, non c’è modo di guardare avanti. Resta soltanto provare e
  ricordarsi com’è andata, e questo si chiama reinforcement learning, o
  apprendimento per rinforzo. Con il tempo il regolamento comincia a
  intravedersi, e si torna a provare le mosse a mente usando quello
  indovinato: per una mossa o due funziona, ma su dieci mosse concatenate ogni
  piccolo errore si somma a quelli precedenti.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Fra le ipotesi implicite della ricerca classica, qui ne cadono tre: modello
  interrogabile ($\mathrm{ris}$ e $c$ disponibili a costo nullo), test di
  arrivo definito e valutazione scrivibile degli stati intermedi. Le altre due,
  esito certo delle azioni e stato pienamente osservabile, cadono già nei
  giochi: in presenza del caso il minimax diventa expectiminimax, con le carte
  coperte si ragiona sul *belief state*, e nel poker a due giocatori servono
  strategie di equilibrio.
- Cade la valutazione: si sostituisce $\mathrm{ev}(s)$ con una stima
  campionaria ottenuta simulando partite fino in fondo, e le simulazioni si
  distribuiscono applicando UCB1 a ogni nodo, cioè risolvendo il dilemma fra
  esplorare e sfruttare. È la ricerca ad albero Monte Carlo
  {cite}`coulom2006efficient,kocsis2006bandit`, costruita per intero nella
  {doc}`sezione su MCTS e AlphaGo </DeepReinforcementLearning/mcts-alphago>`.
  In alternativa, la valutazione si impara dai risultati delle partite.
- Cade il test di arrivo: il problema diventa l’ottimizzazione di una funzione
  obiettivo, la ricerca è locale (salita, ricottura simulata) e non c’è un
  certificato di ottimalità.
- Cade il modello interrogabile: si entra nel reinforcement learning. La
  distinzione operativa è che la ricerca impiega calcolo su futuri immaginati,
  mentre il reinforcement learning impiega esperienza su futuri accaduti; a
  collegare i due approcci sono i metodi che imparano il modello e poi eseguono
  la ricerca al suo interno.
```

`````

Il {doc}`capitolo sul reinforcement learning </ReinforcementLearning/overview>`
comincia dove manca il modello del mondo, e in compenso offre una capacità che
la ricerca, per quanto raffinata, non ha: trasformare il lavoro fatto per una
mossa in esperienza. Della mossa precedente la ricerca conserva al più una
tabella di posizioni già giudicate o una parte dell’albero. La sua valutazione
e il suo modo di ordinare le mosse, però, restano quelli scritti all’inizio: la
partita del giorno prima non le ha insegnato niente. Un agente che impara,
invece, alla seconda partita riparte dal punto a cui era arrivato nella prima.
