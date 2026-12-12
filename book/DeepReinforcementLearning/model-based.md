---
titolo_ricerca: "Model-based RL: Dyna, MuZero e Dreamer"
descrizione: "Come un agente impara anche da un modello del mondo: Dyna,
  l'errore che si compone nei rollout, MuZero, Dreamer e il rischio del model
  exploitation."
---
# Reinforcement learning basato su modello

La prima volta che ti siedi davanti a un gioco da tavolo nuovo, dopo un paio di
mani hai già smesso di muovere a caso. Non ti servono migliaia di partite: ne
bastano due o tre perché tu cominci, mentalmente, a *provare le mosse prima di
farle*. «Se scarto questa carta, lui pesca e chiude… allora no.» Così escludi
la mossa sbagliata nell'immaginazione, prima che ti faccia perdere la partita.

Questa capacità è una delle differenze, ancora oggi evidenti, fra un essere
umano e un agente come il {doc}`DQN <dqn>`. L'altra differenza è la conoscenza
che abbiamo già prima di cominciare a giocare: sappiamo che gli oggetti cadono
e che una chiave apre una porta. Un esperimento mostra quanto conti questa
conoscenza: se al giocatore si tolgono i segnali visivi che gliela richiamano,
il tempo necessario a finire un gioco nuovo passa da circa due minuti a più di
venti {cite}`dubey2018investigating`.

A noi bastano poche partite per capire come si gioca a *Breakout* (il gioco in
cui si abbattono dei mattoncini con una pallina) e un paio d'ore per giocarci
bene, mentre all'agente servono decine di milioni di fotogrammi. Questa
differenza riguarda l’**efficienza nei campioni** (*sample efficiency*), cioè
la quantità di esperienza che serve a un agente per imparare. Il reinforcement
learning basato su modello affronta direttamente questo problema.

Gli algoritmi visti finora per imparare dall'esperienza (Q-learning, DQN, i
metodi a gradiente di policy, DDPG, TD3, SAC) hanno in comune una scelta
implicita: imparano *provando nel mondo*. Eseguono un'azione, osservano che
cosa succede e correggono la propria strategia, senza mai costruirsi una copia
del gioco da consultare per conto proprio. Per questo si chiamano metodi
**model-free**, cioè «senza modello». La ricerca ad albero è un'eccezione, ma
pianifica su un modello che le viene *dato*: le regole del gioco. Un agente
**model-based**, invece, [costruisce un modello dell'ambiente e poi lo usa per
*pianificare*]{.pt-matita}, cioè per provare le mosse nella testa, come al
tavolo da gioco.

## Provare per davvero o provare nella testa

```{figure} ../figures/model-based-loop.svg
:name: fig-model-based-loop
:alt: Anello a quattro blocchi. L'esperienza reale raccolta dall'ambiente addestra un modello appreso della dinamica e della ricompensa; dal modello si srotolano traiettorie immaginate; queste aggiornano policy e valore senza toccare l'ambiente; la policy agisce di nuovo nel mondo. La freccia dalle traiettorie immaginate verso policy e valore è arancione, ed è l'unica dell'anello a non toccare il mondo vero.
:width: 90%

Il ciclo dell'agente che si costruisce un simulatore. Le mosse fatte nel mondo
vero servono ad addestrare il simulatore; lì dentro se ne immaginano tante
altre, e sono quelle a migliorare la strategia. La freccia arancione è il pezzo
immaginato: l'unico che non consuma nessun passo nel mondo vero.
```

Nella figura i cicli sono due. Il primo passa per il mondo vero: l'agente
agisce, osserva che cosa succede e usa le poche transizioni raccolte per
correggere il simulatore. Il secondo, quello con la freccia arancione, si svolge
soltanto nella testa dell'agente. L'idea è [ripetere molte volte il secondo
ciclo, compiendo pochi passi nel primo]{.pt-matita}.

`````{tab} Elementare

Due allievi imparano a guidare. Il primo impara soltanto dagli incidenti: prova
una manovra sull'auto vera e, se va male, ne paga i danni; solo così capisce
che quella manovra non andava fatta. Il secondo, dopo qualche giro, si è
costruito nella testa un piccolo simulatore della macchina («se sterzo così a
questa velocità, il posteriore sbanda») e prova lì dentro le manovre
pericolose, senza rischiare nulla.

Il primo allievo è un agente model-free, che impara soltanto dagli incidenti
veri. Il secondo è un agente model-based: prima impara *come funziona* il
mondo, poi usa questa conoscenza per provare le manovre nell'immaginazione, e
quando guida l'auto vera è già preparato.

Il vantaggio è evidente: ogni giro reale del secondo allievo vale molto di più,
perché da ciascuno ricava decine di prove immaginate. Il rischio, altrettanto
evidente, è fidarsi di un simulatore sbagliato: se nella sua testa le curve sono
più dolci che sulla strada, l'allievo si allena a guidare un'auto che non
esiste.

C'è poi un rischio più insidioso del semplice errore. Il secondo allievo non
prova le manovre a caso, ma cerca la più veloce. Se nella sua testa una certa
curva si può prendere a novanta all'ora, ripete e perfeziona proprio quella
manovra, che però poggia sull'errore del simulatore. Nell'immaginazione la
manovra gli fa segnare il giro record; sulla strada, a quella curva, lo porta
fuori pista.

`````

`````{tab} Superiore

Consideriamo un ambiente di RL descritto da un processo decisionale di Markov,
con dinamica $p(s' \mid s, a)$, cioè la probabilità di raggiungere lo stato
$s'$ eseguendo l'azione $a$ nello stato $s$, e con funzione di ricompensa
$r(s, a)$. Un metodo model-free apprende direttamente dall'interazione la
policy $\pi_\theta(a \mid s)$ oppure i valori $Q(s, a)$ e $V(s)$, senza mai
stimare $p$ e $r$. Un metodo model-based procede in modo opposto: stima dalle
transizioni osservate un modello $\hat p_\psi(s' \mid s, a)$ e
$\hat r_\psi(s, a)$, e lo usa in due modi. Può pianificare, cioè cercare fra
le traiettorie *immaginate* quelle con il ritorno più alto, oppure generare
esperienza sintetica su cui addestrare policy e funzione valore
{cite}`sutton2018reinforcement`.

Il vantaggio atteso è l'efficienza nei campioni: una transizione reale, una
volta incorporata nel modello, permette di generarne molte simulate. Lo
svantaggio ha un nome preciso, **model bias**: il modello $\hat p_\psi$ non
coincide con la dinamica vera, e il suo errore di predizione si propaga lungo
l'orizzonte. Un secondo effetto è ancora più grave: una policy ottimizzata
*dentro* il modello impara a sfruttarne i difetti (*model exploitation*) e
ottiene ritorni immaginari che l'ambiente reale non restituisce. Dagli anni
novanta a oggi i metodi model-based cercano il giusto compromesso fra il
vantaggio e i rischi, cioè quanta fiducia concedere al modello.

`````

## Dyna: intrecciare il vero e l'immaginato

L'idea di provare le mosse su un modello appreso non è nuova: nel 1990 Richard
Sutton, lo stesso autore del manuale classico della materia
{cite}`sutton2018reinforcement`, presenta **Dyna** {cite}`sutton1990integrated`,
e la riprende l'anno dopo in una versione più conosciuta
{cite}`sutton1991dyna`. È un'architettura semplice e insieme lungimirante:
mentre gioca, l'agente impara *contemporaneamente* due cose (una policy, come
gli altri metodi, e un piccolo modello del mondo), e usa il modello per
«ripassare» senza muovere un passo nel mondo.

`````{tab} Elementare

Un fattorino appena arrivato in una zona impara la strada giusta pedalando
molto meno di quanto si penserebbe, perché per ogni svolta percorsa davvero ne
ripassa venti a mente.

Gira in bicicletta con un taccuino, e a ogni svolta ci scrive una riga: «da
piazza del Mercato, girando a destra, si arriva in via Corta». Il giorno in cui
trova il portone che cercava, annota anche quello: «in fondo a via Corta c'è il
portone».

La sera, a casa, non percorre un metro: apre il taccuino, sceglie alcune righe a
caso e su ciascuna ripete il ragionamento che farebbe sul posto. In fondo a via
Corta c'è il portone, quindi via Corta è una buona strada; da piazza del
Mercato, girando a destra, si arriva in via Corta, quindi anche quella svolta è
buona. In questo modo la notizia del portone risale il taccuino all'indietro,
una riga dopo l'altra, mentre la bicicletta resta ferma in cortile.

Dyna si comporta come il fattorino. A ogni passo vero l'agente fa due cose:
corregge le sue valutazioni in base a com'è andata, *e* annota la transizione
(«da qui, con questa mossa, sono finito lì e ho ricevuto questa ricompensa»).
Poi, prima del passo successivo, si concede una ventina di «ripassi»: sceglie a
caso alcune transizioni già annotate e corregge le valutazioni anche su quelle,
con lo stesso calcolo che farebbe sull'esperienza vera. I passi veri restano
pochi e i ripassi sono molti, e per questo la ricompensa si propaga all'indietro
molto più in fretta.

Descritto così, il taccuino somiglia molto al quaderno degli appunti di DQN, e
in questa forma minima la differenza fra i due è piccola. Il quaderno conserva i
ricordi così come sono; il taccuino invece risponde a una domanda: «se da qui
faccio questo, che cosa succede?». Finché le risposte sono soltanto le righe già
scritte, le due cose si equivalgono. Quando invece il taccuino diventa una rete
che generalizza, sa rispondere anche per svolte mai provate, e a quel punto il
ripasso diventa immaginazione.

`````

`````{tab} Superiore

Dyna-Q intreccia *apprendimento diretto* e *planning* attorno alla stessa
funzione $Q(s,a)$. Dopo ogni passo reale $(s, a, r, s')$ esegue due tipi di
aggiornamento. Il primo usa l'esperienza vera:

$$
Q(s, a) \leftarrow Q(s, a) + \alpha \big[\, r + \gamma \max_{a'} Q(s', a') -
Q(s, a) \,\big],
$$

e memorizza la transizione nel modello: $\text{modello}(s,a) \leftarrow (r,
s')$. Nell'aggiornamento $\alpha$ è il tasso di apprendimento e $\gamma$ il
fattore di sconto. Il secondo tipo di aggiornamento è il planning, ripetuto $n$
volte: Dyna-Q campiona una coppia $(s, a)$ già osservata, ne recupera $(r, s')$
dal modello e applica lo stesso aggiornamento, a partire questa volta da
esperienza simulata invece che vissuta.

Con $n$ grande ogni interazione reale produce quindi molti aggiornamenti
immaginati, e la propagazione dei valori accelera drasticamente. Su questa idea
si fonda tutto il model-based moderno: separare l'esperienza, reale e costosa,
dagli aggiornamenti, economici e ripetibili nel modello.

Il modello tabellare conserva una sola coppia $(r,s')$ per ogni $(s,a)$, e
presuppone quindi un ambiente deterministico e stazionario. In un ambiente
stocastico lo si sostituisce con una distribuzione sugli esiti, oppure con i
campioni osservati, estratti secondo le loro frequenze. Se invece la dinamica
cambia nel tempo, il modello diventa obsoleto. Dyna-Q+ lo mantiene aggiornato
spingendo l'agente a riprovare nel mondo vero le coppie trascurate: nei passi di
planning aggiunge un premio $\kappa\sqrt{\tau}$ alle coppie che non vengono
provate da $\tau$ passi {cite}`sutton2018reinforcement`.

Finché il modello restituisce soltanto transizioni già viste, il planning di
Dyna-Q coincide di fatto con un replay di quelle transizioni. La differenza
rispetto alla memoria di replay di DQN nasce quando il modello generalizza a
coppie mai osservate.

`````

Proviamo Dyna su un ambiente minuscolo, un corridoio di sei caselle. Si parte
dalla casella più a sinistra, l'obiettivo è la casella più a destra e la
ricompensa arriva soltanto quando si entra nell'obiettivo. Il nome completo
dell'algoritmo è Dyna-Q: la $Q$ viene dal Q-learning, perché l'algoritmo
aggiorna gli stessi valori, cioè quanto vale ciascuna azione in ciascuna
casella.

Prima di eseguire il codice bisogna scegliere che cosa osservare. Verrebbe
naturale controllare la strategia appresa e verificare che dica «vai sempre a
destra». Il corridoio però è così facile che anche il Q-learning tabellare,
senza un solo ripasso, impara la stessa strategia, e quindi guardarla non
distingue i due casi. Ciò che il ripasso cambia è la velocità con cui la
ricompensa si propaga all'indietro fino allo stato di partenza.

Per questo il codice esegue lo stesso ciclo due volte, con i ripassi e senza.
Un episodio è una partita dall'inizio alla fine: se ne giocano trenta, e dopo
ciascuno il codice registra quanto vale, per l'agente, trovarsi nella casella
di partenza. Un valore pari a zero vuol dire «da qui non ho ancora imparato che
si può ottenere una ricompensa»; un valore che cresce indica che la notizia
della ricompensa sta arrivando fino alla partenza. L'intero esperimento si
ripete con dieci semi diversi.

```python
import numpy as np

# Ambiente: corridoio di 6 stati; l'obiettivo e' lo stato 5 (assorbente).
# Azioni: 0 = sinistra, 1 = destra. Ricompensa +1 solo entrando nell'obiettivo.
n_stati, n_azioni, goal = 6, 2, 5

def passo(s, a):
    s2 = min(s + 1, goal) if a == 1 else max(s - 1, 0)
    return s2, (1.0 if s2 == goal else 0.0), (s2 == goal)

def dyna(n_plan, seme, episodi=30):
    """Dyna-Q. Con n_plan=0 e' Q-learning tabellare puro: nessun ripasso."""
    rng = np.random.default_rng(seme)
    Q = np.zeros((n_stati, n_azioni))
    modello = {}                       # (s, a) -> (r, s2): la dinamica APPRESA
    alpha, gamma, eps = 0.1, 0.95, 0.1
    valore_partenza = []               # quanto vale lo stato 0, episodio per episodio
    for _ in range(episodi):
        s = 0
        for _ in range(100):
            if rng.random() < eps:
                a = int(rng.integers(n_azioni))
            else:                      # argmax con i pareggi rotti a caso
                a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2, r, fine = passo(s, a)
            # 1) aggiornamento dall'esperienza REALE
            Q[s, a] += alpha * (r + gamma * Q[s2].max() - Q[s, a])
            modello[(s, a)] = (r, s2)  # memorizza la transizione osservata
            # 2) n passi di PLANNING su transizioni gia' viste (esperienza immaginata)
            viste = list(modello.keys())
            for _ in range(n_plan):
                sp, ap = viste[rng.integers(len(viste))]
                rp, s2p = modello[(sp, ap)]
                Q[sp, ap] += alpha * (rp + gamma * Q[s2p].max() - Q[sp, ap])
            s = s2
            if fine:
                break
        valore_partenza.append(Q[0].max())
    return np.argmax(Q, axis=1), np.array(valore_partenza)

SEMI = range(10)
for n_plan in (0, 20):
    esiti = [dyna(n_plan, s) for s in SEMI]
    v = np.array([e[1] for e in esiti])          # (semi, episodi)
    print(f"n_plan={n_plan:2d} | policy appresa (0=sx, 1=dx): "
          f"{esiti[0][0][:goal].tolist()}")
    print(f"           valore dello stato di partenza, mediana su {len(SEMI)} semi: "
          f"dopo 3 episodi {np.median(v[:, 2]):.3f}, "
          f"dopo 10 {np.median(v[:, 9]):.3f}, alla fine {np.median(v[:, -1]):.3f}")
```

Come previsto, la strategia appresa è la stessa nei due casi, `[1, 1, 1, 1, 1]`,
cioè «vai sempre a destra». Il valore della casella di partenza, invece,
cambia. Senza ripassi, dopo tre episodi vale ancora $0{,}000$, perché la
notizia della ricompensa non è ancora arrivata fino alla partenza, e dopo
trenta episodi si ferma a $0{,}156$. Con venti ripassi per ogni passo vero,
dopo tre episodi vale già $0{,}200$, dopo dieci $0{,}808$ e alla trentesima
partita $0{,}815$.

Il valore $0{,}815$ è quello esatto, e lo si può calcolare a mano con lo sconto
delle ricompense lontane, introdotto nella
{doc}`sezione sugli MDP </ReinforcementLearning/mdp-valore>`: nel codice ogni
passo di attesa moltiplica la ricompensa per $\gamma = 0{,}95$.

Chi si trova nella casella accanto all'obiettivo riceve $1$ al passo
successivo, e per lui quella ricompensa vale $1$. Chi sta una casella più
indietro deve aspettare un passo in più, e per lui la stessa ricompensa vale
$0{,}95$; due caselle più indietro vale $0{,}95\times0{,}95$. Dalla partenza
al traguardo ci sono cinque passi, ma con l'ultimo la ricompensa arriva subito,
senza attesa: i passi di attesa sono quindi quattro, e il valore a cui deve
arrivare la casella di partenza è $0{,}95^{4} \approx 0{,}815$.

In definitiva, il vantaggio del model-based si vede nel confronto finale.
Dopo trenta episodi per ciascuna versione, il ripasso ha portato il valore
della casella di partenza a $0{,}815$, cioè dove doveva arrivare; senza
ripassi il valore si è fermato a $0{,}156$, cinque volte più in basso e ancora
molto lontano dal valore esatto. Se avessimo guardato soltanto la policy,
avremmo concluso che i ripassi non cambiano niente, e ci saremmo sbagliati:
[il vantaggio c'è e sta nella velocità con cui il valore arriva fino alla
casella di partenza]{.pt-matita}.

## L'errore del modello si compone lungo il rollout

Nell'esempio, Dyna «immagina» transizioni di *un solo passo*, già osservate, e
non intere traiettorie inventate dal modello. La ragione è il problema
strutturale di ogni approccio basato su modello: più la traiettoria immaginata,
detta *rollout*, si allunga, più l'errore del modello si accumula, perché ogni
previsione parte da uno stato già sbagliato. In particolare, se la dinamica
amplifica le perturbazioni, l'errore cresce in modo esponenziale con la
lunghezza del rollout.

`````{tab} Elementare

Succede come nel gioco del telefono senza fili: il primo bambino sussurra la
frase giusta, ognuno la ripete con un piccolo errore, e dopo dieci passaggi la
frase è irriconoscibile. Un modello del mondo fa lo stesso quando gli chiedi un
sogno lungo, cioè di immaginare molti passi uno dopo l'altro. La prima
previsione è quasi giusta, ma la seconda parte da quella previsione «quasi»
giusta, la terza dal «quasi del quasi», e l'errore cresce a ogni passo.

*Quanto* cresca, però, dipende dal mondo che stai immaginando. Alcuni sistemi
tornano da soli in equilibrio, come una biglia in fondo a una scodella: lì uno
scarto piccolo resta piccolo per sempre, e si può sognare a lungo senza troppi
danni. Altri sistemi sono instabili, come una biglia in equilibrio sulla
scodella rovesciata: lì ogni passaggio ingrandisce lo scarto invece di ridurlo,
e bastano pochi passi perché il sogno non abbia più niente a che vedere con la
realtà.

Il terzo caso, il più insidioso, è una scodella lunga e storta. Anche lì la
biglia alla fine arriva in fondo, e chi guarda soltanto dove si ferma scambia la
scodella per un sistema tranquillo. Prima di fermarsi, però, la biglia compie
un giro larghissimo, e durante quel giro due biglie partite vicine si
allontanano parecchio l'una dall'altra. Un sogno corto si svolge tutto dentro
quel giro: lo scarto cresce mentre si sogna, anche se più tardi si sarebbe
riassorbito.

Quasi mai sai in quale di questi mondi ti trovi, e quindi [le previsioni su cui
puoi contare sono quelle a breve termine]{.pt-matita}. Il rimedio è semplice, e
la sua formulazione più seguita risale al 2019, con un algoritmo chiamato
**MBPO** («ottimizzare la strategia basandosi su un modello»). Invece di far
partire i sogni dall'inizio della partita e di portarli avanti per molti passi,
MBPO parte da una situazione *vera*, già visitata, e immagina soltanto pochi
passi. I sogni restano corti e ancorati alla realtà, e l'errore non fa in tempo
ad accumularsi.

`````

`````{tab} Superiore

Consideriamo una dinamica deterministica: in questo caso lo scarto è una
distanza fra due stati e non fra due distribuzioni. Nel caso stocastico la
stessa idea vale ancora, ma va riscritta con la distanza di Wasserstein, e la
costante non è più la stessa. Supponiamo che la dinamica vera $f$ sia
$L$-Lipschitz nello stato, cioè che moltiplichi al più per $L$ la distanza fra
due stati, e che il modello $\hat f$ sbagli al più di $\epsilon$ in ogni stato
raggiunto dal rollout, cioè $\lVert \hat f(s,a) - f(s,a)\rVert \le \epsilon$.
Confrontiamo infine la traiettoria vera e quella immaginata a parità di
azioni. Per la disuguaglianza triangolare, lo scarto $e_k$ fra stato
immaginato e stato vero soddisfa allora $e_k \le \epsilon + L\,e_{k-1}$, con
$e_0 = 0$, e dopo $k$ passi è maggiorato da

$$
\epsilon \sum_{i=0}^{k-1} L^{\,i} ,
$$

e a seconda della costante di Lipschitz si distinguono tre regimi, molto
diversi fra loro.

Per $L>1$ la somma cresce esponenzialmente in $k$, ed è questo il caso che
rende l'accumulo dell'errore un problema. Un sistema instabile ha
necessariamente $L>1$, ma non vale il viceversa: una dinamica che alla lunga
riassorbe gli scostamenti può intanto allargare lo scarto di decine di volte
nei pochi passi in cui si svolge il rollout.

Per $L=1$ la crescita è lineare, $k\epsilon$: è il caso limite, non il caso
tipico. Per $L<1$, infine, cioè quando la dinamica è contrattiva e gli
scostamenti si riassorbono da sé, lo scarto è limitato da $\epsilon/(1-L)$ e
smette di crescere. Ad esempio, con $\epsilon = 0{,}01$ e $L=0{,}5$, dopo
cinquanta passi la maggiorazione vale $0{,}020$, contro i $0{,}500$ che darebbe
la crescita lineare, e già dal ventesimo passo resta ferma su quel valore.

Questo accumulo prende il nome di **compounding error** e impone un
compromesso: i rollout lunghi forniscono più segnale di addestramento, ma un
segnale sempre meno affidabile; e [quanto sia affidabile lo stabilisce il
sistema, non il solo orizzonte]{.pt-matita}.

La maggiorazione è inoltre ottimista per costruzione. Richiede che l'errore del
modello resti sotto $\epsilon$ in ogni stato raggiunto, mentre un modello
appreso è accurato soprattutto vicino ai dati, e il rollout, accumulando
errori, se ne allontana. Se poi le azioni sono scelte da una policy $\pi$ che
dipende dallo stato, nella $L$ entra anche la costante di Lipschitz $L_\pi$
della policy: se $f$ è Lipschitz con costante $L_s$ nello stato e $L_a$
nell'azione, la costante dell'anello chiuso è $L_s + L_a L_\pi$.

MBPO (*Model-Based Policy Optimization*, Janner et al., 2019
{cite}`janner2019trust`) affronta il compromesso con un'idea che sta già nel
titolo del lavoro: *When to Trust Your Model*, «quando fidarsi del modello».
Invece di srotolare lunghe traiettorie a partire dallo stato iniziale, MBPO
esegue rollout brevi, spesso di uno o pochi passi, che *si diramano da stati
reali* campionati dal buffer di esperienza. In questo modo il modello viene
interrogato solo dove è più affidabile, cioè vicino agli stati visitati. In
pratica il modello è un *ensemble* di reti probabilistiche, che rappresenta
anche la propria incertezza. Le transizioni sintetiche così generate alimentano
un algoritmo model-free off-policy, SAC.

L'analisi degli autori lega esplicitamente il divario di ritorno all'errore del
modello *e* alla lunghezza del rollout. Presa alla lettera, però, è troppo
pessimista e porterebbe sempre a preferire i soli dati reali: l'uso del modello
si giustifica soltanto se nell'analisi si inserisce una stima empirica di
quanto il modello generalizza. Ne derivano i rollout corti, con cui MBPO
sfrutta il modello dove aiuta e lo evita dove sbaglia.

L'idea dell'ensemble viene da PETS (*Probabilistic Ensembles with Trajectory
Sampling*, Chua e colleghi {cite}`chua2018deep`), un metodo che usa il modello
per pianificare senza alcuna policy appresa. Ogni rete dell'ensemble predice
una gaussiana sullo stato successivo: la varianza della gaussiana rappresenta il
rumore dell'ambiente (incertezza aleatoria), mentre il disaccordo fra le reti
rappresenta ciò che i dati non hanno ancora determinato (incertezza
epistemica). A ogni passo reale il *cross-entropy method* cerca la sequenza di
azioni migliore su un orizzonte $H$, valutandola con traiettorie propagate
nell'ensemble; poi si esegue soltanto la prima azione e si ricomincia. Questo
schema si chiama *model predictive control*. Poiché non c'è una policy
appresa, il costo si sposta dall'addestramento alla decisione: per ogni azione
si valutano qualche migliaio di sequenze di $H$ passi, ciascuna propagata su
una ventina di traiettorie.

`````

## MuZero: pianificare senza conoscere le regole

Dyna e MBPO si costruiscono un modello che cerca di riprodurre il mondo: dati lo
stato e la mossa, predice lo stato successivo e la ricompensa. AlphaZero, nella
{doc}`sezione sulla ricerca ad albero <mcts-alphago>`, non doveva imparare un
modello, perché glielo fornivano le regole del gioco, e dentro quel modello
pianificava in profondità.

Nel novembre 2019 un gruppo di DeepMind presenta **MuZero**
{cite}`schrittwieser2020mastering`, pubblicato su *Nature* l'anno dopo. MuZero
compie un passo che sembra un gioco di prestigio: pianifica in profondità come
AlphaZero, ma *senza ricevere le regole del gioco*, usando un modello imparato
come quello di Dyna; e quel modello non cerca nemmeno di riprodurre il mondo.

In altri termini, [il modello che MuZero si costruisce conserva, al posto del
mondo, un riassunto: il minimo che serve a decidere]{.pt-matita}. Questo
riassunto si chiama **latente**, una parola che significa «nascosto»: dentro il
latente, infatti, la scacchiera non compare più.

`````{tab} Elementare

MuZero è l'erede di AlphaZero, l'algoritmo che nella {doc}`sezione sulla
ricerca ad albero Monte Carlo <mcts-alphago>` abbiamo visto padroneggiare Go,
scacchi e shogi partendo dalle sole regole. Ad AlphaZero le regole venivano
*date*: per ogni mossa sapeva con esattezza quale posizione ne sarebbe seguita.
MuZero invece non riceve le regole, e giocando impara un modello proprio.
Questo modello, però, non ridisegna la scacchiera pezzo per pezzo: è soltanto
un modello «da stratega».

Immagina un maestro di scacchi che ragiona per sensazioni. Quando calcola dieci
mosse in avanti non visualizza la posizione di ogni pedone, ma tiene in testa
soltanto ciò che gli serve per rispondere a tre domande: «questa mossa mi
avvicina alla vittoria? chi è in vantaggio? che ricompensa arriva adesso?».
MuZero impara questo riassunto astratto, il minimo necessario per pianificare,
e scarta il resto; poi, dentro il riassunto, esplora a fondo le linee più
promettenti prima di decidere.

`````

`````{tab} Superiore

MuZero apprende un modello latente composto da tre funzioni, addestrate
congiuntamente end-to-end:

$$
s^0 = h_\psi(o_{\le t}), \qquad
(s^{k+1}, \hat r^{k+1}) = g_\psi(s^k, a^k), \qquad
(\hat \pi^k, \hat v^k) = f_\psi(s^k).
$$

La funzione di *rappresentazione* $h_\psi$ codifica le osservazioni passate
$o_{\le t}$ in uno stato latente iniziale $s^0$. La funzione di *dinamica*
$g_\psi$, dati lo stato latente $s^k$ e un'azione ipotetica $a^k$, predice il
latente successivo $s^{k+1}$ e la ricompensa $\hat r^{k+1}$. Infine la funzione
di *predizione* $f_\psi$ ricava dallo stato latente una policy $\hat \pi^k$ e un
valore $\hat v^k$.

Osserviamo che lo stato latente $s^k$ non è addestrato a ricostruire
l'osservazione: non deve rappresentare i pixel, ma soltanto contenere ciò che
serve a predire *policy, valore e ricompensa*, cioè le tre quantità utili alla
pianificazione. Su un tratto di $K = 5$ passi srotolati dentro il modello, la
funzione di perdita è

$$
\mathcal{L}(\psi) = \sum_{k=0}^{K}\Big[\ell^{v}\big(z_{t+k}, \hat v^{k}\big) +
\ell^{p}\big(\pi_{t+k}, \hat \pi^{k}\big)\Big] +
\sum_{k=1}^{K}\ell^{r}\big(u_{t+k}, \hat r^{k}\big) + c\,\lVert\psi\rVert^2 ,
$$

dove $u_{t+k}$ è la ricompensa osservata, $\pi_{t+k}$ la distribuzione delle
visite prodotta dalla ricerca e $z_{t+k}$ il ritorno a $n$ passi, che si chiude
con il valore stimato dalla ricerca. Negli Atari $n = 10$; nei giochi da
tavolo il ritorno è invece il risultato della partita. Le funzioni $\ell^v$,
$\ell^p$ e $\ell^r$ sono le perdite sul valore, sulla policy e sulla
ricompensa, e $c$ pesa la regolarizzazione dei parametri.

Su questo modello latente MuZero esegue una ricerca ad albero Monte Carlo
(MCTS), la stessa idea di AlphaGo {cite}`silver2016mastering` e del suo
successore AlphaZero {cite}`silver2018general`, srotolata però dentro il
modello appreso anziché su un simulatore dato. Ne risultano prestazioni pari a
quelle di AlphaZero su Go, scacchi e shogi, *senza* che le regole vengano
fornite. Lo stesso metodo funziona anche sui giochi Atari, dove l'emulatore
esiste ma non viene dato all'agente come modello. Le regole non scompaiono del
tutto: alla radice della ricerca, dove l'ambiente si può interrogare, MuZero
conosce le mosse ammesse, mentre dentro l'albero non le conosce.

`````

## Dreamer: allenare la policy nel sogno

Finora abbiamo visto due modi di usare un modello. Dyna immagina un passo alla
volta e con ciascuno aggiorna le proprie stime; MuZero, al momento di decidere,
si ferma ed esplora un albero di continuazioni. Il terzo modo, quello degli
algoritmi Dreamer, consiste nel costruire un simulatore interno dell'ambiente,
un *world model*, trattato nella
{doc}`sezione sui mondi in miniatura </WorldModels/mondi-in-miniatura>`, e
nell'addestrare la strategia *interamente lì dentro*, senza mai fermarsi a
pianificare.

[Il terzo modo sfrutta il fatto che simulatore e strategia sono reti neurali, e
quindi derivabili]{.pt-matita}. Se le azioni sono continue (quanta spinta dare,
quanto sterzare), il gradiente del ritorno immaginato può risalire il rollout,
passo dopo passo, fino ai parametri della strategia. La strategia impara così
non solo *che* un tratto è andato male, ma anche *di quanto* andava spostata
ciascuna azione. Un'azione discreta, cioè una scelta fra le voci di un menu
come nei giochi Atari, non ha derivata: in quel caso si torna allo stimatore di
REINFORCE, che la terza versione, DreamerV3, usa per tutte le azioni.

Anche in questo caso la simulazione si svolge nello spazio latente: a ogni
passo il simulatore predice lo stato latente successivo, senza ricostruire le
osservazioni visive.

`````{tab} Elementare

La sera prima della gara, un pilota ripassa il circuito a occhi chiusi, curva
per curva. Non consuma benzina e non rischia incidenti: ha la pista in testa, e
lì dentro può ripassarla tutte le volte che vuole. Gli algoritmi della famiglia
**Dreamer** fanno lo stesso: si costruiscono un modello del gioco, addestrano il
pilota *solo dentro il sogno* e lo riportano nel mondo vero già allenato.

Da una curva ripassata male, poi, il pilota non ricava soltanto che è andata
male: ripercorrendola a ritroso capisce, punto per punto, di quanto avrebbe
dovuto girare il volante. Così funzionano le prime versioni di Dreamer. La
terza versione rinuncia a questo vantaggio per usare un metodo solo, che
funziona anche dove le scelte sono voci di un menu, e dal ripasso ricava
soltanto se la curva è andata bene o male.

Il ripasso, però, non copre mai il giro intero. Il pilota riparte da un punto
della pista in cui è passato davvero nel pomeriggio e prosegue per un tratto
breve, la curva e l'uscita; poi ricomincia da un altro punto vero. Più a lungo
si procede a occhi chiusi, più la pista immaginata si discosta da quella su cui
si correrà.

Questa linea di ricerca ha un antenato nei «mondi in miniatura» di Ha e
Schmidhuber {cite}`ha2018world`, con l'agente che imparava a schivare palle di
fuoco esercitandosi nel proprio sogno, e arriva fino a DreamerV3 di Danijar
Hafner e colleghi {cite}`hafner2023mastering`. Con la *stessa* configurazione,
senza ritocchi, DreamerV3 padroneggia oltre 150 compiti diversi (robot
simulati, giochi Atari, navigazione 3D), e riesce persino a raccogliere
diamanti in *Minecraft* partendo da zero, senza che nessuno gli mostri come si
fa.

`````

`````{tab} Superiore

Dreamer apprende un modello ricorrente dello stato nello spazio latente e vi
addestra un actor-critic, cioè uno dei metodi visti nella {doc}`sezione sul
gradiente di policy <policy-gradient>`. L'addestramento avviene su rollout
immaginati di una quindicina di passi, chiusi dai $\lambda$-ritorni del critico
per contenere il compounding error. Nelle prime versioni l'attore impara per
retropropagazione attraverso il modello quando le azioni sono continue, mentre
per le azioni discrete DreamerV2 {cite}`hafner2021mastering` adotta lo
stimatore di REINFORCE. DreamerV3
{cite}`hafner2023mastering` usa REINFORCE per tutte le azioni e aggiunge
normalizzazioni robuste di osservazioni, ricompense e ritorni. Queste
normalizzazioni rendono lo stesso insieme di iperparametri valido su domini
radicalmente diversi, e dimostrano così che un agente model-based può essere
*generalista*.

La parentela con Dyna è diretta, perché anche qui attore e critico imparano da
esperienza sintetica generata da un modello appreso; il modello però è una rete
profonda che opera in uno spazio latente, non una tabella di transizioni. In
particolare, è l'RSSM (*recurrent state-space model*, modello ricorrente a
spazio di stati) introdotto da PlaNet {cite}`hafner2019learning`, che
combina una memoria deterministica e un codice stocastico. L'architettura
completa (encoder, modello ricorrente, rollout latente) è descritta nella
{doc}`sezione sulla linea Dreamer </WorldModels/mondi-in-miniatura>`, mentre la
proposta di LeCun con le architetture JEPA, frontiera di questa linea di
ricerca, è nella {doc}`sezione che la racconta </WorldModels/jepa>`.

`````

In PyTorch un modello della dinamica, come quelli su cui si basano i metodi
appena visti, ha una forma semplice: dati lo stato e l'azione, predice lo stato
successivo e la ricompensa. Lo si addestra per regressione sulle transizioni
osservate, con l'errore quadratico su entrambe le uscite. La traiettoria
«immaginata» si ottiene poi applicando il modello più volte di seguito, per un
numero di passi volutamente piccolo.

```python
import torch
from torch import nn

class ModelloDinamica(nn.Module):
    """Modello appreso: da (stato, azione) predice stato successivo e ricompensa."""
    def __init__(self, dim_s, dim_a, dim_h=200):
        super().__init__()
        self.corpo = nn.Sequential(
            nn.Linear(dim_s + dim_a, dim_h), nn.SiLU(),
            nn.Linear(dim_h, dim_h), nn.SiLU(),
        )
        self.testa_stato = nn.Linear(dim_h, dim_s)    # variazione dello stato
        self.testa_ricompensa = nn.Linear(dim_h, 1)   # ricompensa predetta

    def forward(self, s, a):                          # s: (B, dim_s), a: (B, dim_a)
        h = self.corpo(torch.cat([s, a], dim=-1))
        s_succ = s + self.testa_stato(h)              # residuo: predice il cambiamento
        r = self.testa_ricompensa(h).squeeze(-1)      # (B,)
        return s_succ, r

# Rollout BREVE immaginato (stile MBPO): parte da stati reali, pochi passi.
# Qui si vede solo la forma: il modello non e' addestrato.
modello = ModelloDinamica(dim_s=4, dim_a=1)
policy = nn.Sequential(nn.Linear(4, 1), nn.Tanh())    # strategia giocattolo
s = torch.randn(32, 4)            # 32 stati (casuali, al posto di quelli veri)
for _ in range(3):                                    # orizzonte corto: 3 passi
    a = policy(s)                                     # (32, 1)
    s, r = modello(s, a)                              # transizioni SINTETICHE
```

## Quando il sogno inganna: il model exploitation

Resta però un problema di fondo, che nessun risultato spettacolare elimina:
[una policy addestrata dentro un modello tende a sfruttarne i
difetti]{.pt-matita}. Il fenomeno si chiama **model exploitation**, o
sfruttamento del modello. Se il modello sbaglia in modo sistematico, ad esempio
perché sopravvaluta una ricompensa o dimentica un ostacolo, l'ottimizzazione
trova quegli errori, e ne nascono policy che ottengono ritorni
immaginari altissimi e falliscono nel mondo vero. Un esempio classico compare
nella {doc}`sezione sui mondi in miniatura </WorldModels/mondi-in-miniatura>`:
l'agente che, dentro il proprio sogno di *Doom*, trova movimenti grazie ai
quali le palle di fuoco si spengono mentre si formano.

Bisogna quindi decidere quanto fidarsi del modello, e la scelta è un
compromesso strutturale fra due estremi. Da una parte c'è la fiducia nel
modello: rollout lunghi, strategia addestrata interamente nell'immaginazione e
pochissima esperienza vera; così, però, la strategia eredita per intero
l'errore sistematico del modello. Dall'altra parte c'è la prudenza: rollout
corti che partono da situazioni già visitate, e più modelli addestrati in
parallelo per vedere dove concordano e dove no. In questo modo si è più
robusti, ma si torna a usare più esperienza vera.

Il disaccordo fra i modelli, di per sé, non dice quale di essi abbia ragione:
segnala che i dati visti non bastavano a stabilirlo, e indica quindi dove non
conviene fidarsi del modello. I metodi model-free, d'altra parte, non hanno
nessun modello di cui sfruttare i difetti, e restano competitivi quando i
campioni costano poco. Nessun punto fra i due estremi è il migliore in ogni
caso, e scegliere dove collocarsi è ancora oggi una questione di ricerca aperta.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un agente model-free impara soltanto dagli incidenti nel mondo vero; un
  agente model-based si costruisce prima nella testa un simulatore del mondo e
  prova lì dentro le manovre, senza rischiare nulla. Così risparmia esperienza,
  ma rischia di allenarsi su un'auto che non esiste.
- Dyna (Sutton, 1990) è il capostipite: dopo ogni passo vero l'agente corregge
  le sue valutazioni e annota che cosa è successo, poi si concede qualche
  "ripasso", scegliendo a caso fra le transizioni annotate. A ogni passo vero
  corrispondono tanti ripassi immaginati, e la ricompensa si propaga
  all'indietro molto più in fretta: nel corridoio dell'esempio, a parità di
  partite giocate, la casella di partenza arriva a un valore cinque volte più
  alto, che è anche quello esatto.
- Immaginare molti passi in avanti somiglia al gioco del telefono senza fili:
  ogni previsione parte da una precedente già un po’ sbagliata, e l'errore
  cresce a ogni passaggio. *Quanto* cresca dipende dal sistema. Dove gli
  scarti si riassorbono, l'errore resta piccolo per sempre; dove il sistema li
  ingigantisce, l'errore esplode in pochi passi; il caso più insidioso è il
  sistema che alla lunga si calma ma intanto, mentre si sogna, allarga gli
  scarti. Il rimedio è tenere i sogni corti e farli partire da situazioni già
  visitate: è l'idea di MBPO, e così l'errore non fa in tempo ad accumularsi.
- MuZero (2020) non riceve le regole del gioco. Giocando impara un modello che
  non ridisegna la scacchiera pezzo per pezzo, ma conserva soltanto il
  riassunto (il latente) che serve a rispondere alle domande «chi è in
  vantaggio, che ricompensa arriva ora, quale mossa conviene»; dentro questo
  riassunto esplora a fondo le linee promettenti prima di decidere. È l'erede
  di AlphaZero, che invece riceveva le regole già scritte.
- Dreamer allena il pilota interamente dentro il sogno, e DreamerV3 funziona
  con la stessa configurazione su oltre 150 compiti diversi. Il limite di fondo
  però resta: una strategia vale quanto il mondo immaginario in cui è
  cresciuta, e tende a trovarne e a sfruttarne le crepe.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un metodo model-free impara interagendo con l'ambiente reale; un metodo
  model-based apprende prima la dinamica $\hat p_\psi(s' \mid s, a)$ e la
  ricompensa, poi *pianifica* dentro il modello. Il vantaggio è l'efficienza
  nei campioni, il rischio è il model bias.
- Dyna (Sutton, 1990) è il capostipite: intreccia aggiornamenti basati
  sull'esperienza reale e aggiornamenti basati su esperienza «immaginata»,
  campionata dal modello appreso.
- L’errore si accumula lungo il rollout (compounding error) ed è maggiorato da
  $\epsilon\sum_{i<k}L^{\,i}$: la maggiorazione è esponenziale in $k$ appena la
  dinamica amplifica le perturbazioni ($L>1$), lineare solo nel caso limite
  $L=1$ e limitata se la dinamica è contrattiva. MBPO (Janner et al., 2019)
  aggira il problema con rollout *brevi* diramati da stati reali, e usa così il
  modello solo dove è affidabile.
- MuZero (Schrittwieser et al., 2020) apprende un modello *latente*, addestrato
  a predire policy, valore e ricompensa, e pianifica con MCTS *senza conoscere
  le regole* del gioco: è l'erede di AlphaZero, che riceveva il modello già
  pronto.
- Dreamer (Hafner et al.) addestra la policy interamente nell'immaginazione
  latente, e DreamerV3 è generalista su oltre 150 compiti. Il limite di fondo
  non cambia: la policy è buona quanto il modello in cui è cresciuta.
```
`````
