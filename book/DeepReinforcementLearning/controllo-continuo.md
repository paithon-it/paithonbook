---
titolo_ricerca: "Controllo continuo: DDPG, TD3 e SAC"
descrizione: "Come si addestra un agente con azioni continue: DDPG, le
  correzioni di TD3, l'esplorazione di SAC, uno schema in PyTorch e i limiti dei
  tre metodi."
---
# Controllo continuo: DDPG, TD3, SAC

Dopo i metodi di ricerca, che prima di muovere esaminano le mosse possibili,
torniamo ai metodi che scelgono l'azione direttamente, senza guardare avanti.
Un joystick Atari ha nove posizioni (su, giù, sinistra, destra, le quattro
diagonali e il centro), che combinate con il pulsante, premuto o no, danno
diciotto azioni; molti giochi ne usano meno, e *Breakout*, ad esempio, ne usa
quattro. Fra queste azioni il Deep Q-Network sceglie stimando il valore di
ciascuna e prendendo quella con il valore più alto. Nel codice questa
operazione si chiama `argmax`, e restituisce *quale* voce ha il valore
massimo, non il valore stesso.

Considera invece un braccio robotico con sette giunti, o un robot a quattro
zampe che deve imparare a camminare. A ogni istante chi lo comanda non sceglie
fra "sinistra" e "destra", ma decide *quanta spinta* dare a ciascun motore. La
spinta è un numero reale: può essere negativa, per frenare, e può valere
$3{,}4$ come $3{,}41$. In altri termini, [le azioni non formano un elenco da
scorrere, ma un continuo di forze da dosare]{.pt-matita}.

È il problema annunciato in fondo alla {doc}`sezione su DQN <dqn>`. Per trovare
l'azione con il valore più alto, infatti, bisogna esaminare le azioni una per
una. Con i pulsanti di un joystick è possibile; con uno sterzo, un acceleratore
o sette giunti che si muovono insieme, invece, le combinazioni sono infinite, e
non è più possibile esaminarle tutte.

I metodi a {doc}`gradiente di policy <policy-gradient>` (REINFORCE,
actor-critic, A3C, PPO) non hanno questo problema, perché imparano
direttamente la policy, e una policy può restituire una quantità continua,
come la spinta da dare a un motore, senza sceglierla da un elenco.

Questi metodi hanno però due limiti. Il primo è che sono *on-policy*, mentre
DQN è *off-policy*. In un metodo on-policy un'esperienza serve soltanto finché
la policy che l'ha prodotta coincide con quella attuale, cioè per pochi
aggiornamenti, e poi va scartata: PPO la riusa per qualche passata, non di più.
Il secondo è la
varianza alta delle loro stime: la stessa policy, se si ripete la prova,
produce gradienti molto diversi fra loro. Su un robot vero, dove ogni
tentativo richiede tempo e logora i componenti, sono due svantaggi pesanti.

Servono quindi metodi che uniscano i pregi delle due famiglie: azioni continue,
come nei metodi a gradiente di policy, e il riuso delle esperienze passate
attraverso la memoria di replay, come in DQN.

## Il problema del controllo continuo

`````{tab} Elementare

Quando le azioni possibili sono poche, decidere è come scegliere da un menu:
leggi il "voto" di ogni piatto e prendi quello con il voto più alto. Con le
azioni continue, invece, il menu ha infinite righe, e non puoi leggerle tutte:
non finiresti mai di scorrerlo.

La soluzione è rinunciare a cercare il voto più alto confrontando le righe una
per una. Accanto al *critico*, il giudice che assegna i voti, si mette un
secondo personaggio, l’*attore*, che guarda la situazione e propone
direttamente la forza da applicare. In questo modo [il giudice non deve più
esaminare infinite possibilità, ma soltanto dire all'attore se l'azione
proposta è buona]{.pt-matita} e in quale direzione correggerla.

C'è poi un secondo requisito, che con il menu non ha niente a che fare: le
prove già fatte non vanno sprecate. Ogni azione tentata, insieme al suo esito,
viene annotata su un quaderno, e da lì la si riprende per imparare ancora,
anche molto tempo dopo, quando l'attore ha già cambiato modo di agire. Per
un robot vero, dove ogni tentativo consuma cinghie e ingranaggi, è il quaderno
a rendere praticabile l'apprendimento.

`````

`````{tab} Superiore

Nel controllo continuo lo spazio delle azioni è $\mathcal{A}\subseteq
\mathbb{R}^{n}$: ogni azione è un vettore di $n$ comandi reali (le coppie ai
giunti, lo sterzo, l'accelerazione). Il Q-learning sceglie l'azione con

$$
\mathbf{a}^\star = \arg\max_{\mathbf{a}\in\mathcal{A}} Q(s,\mathbf{a}),
$$

un problema di ottimizzazione da risolvere *a ogni passo* e in ogni stato. Se
$\mathcal{A}$ è discreto e piccolo, basta una scansione di tutte le azioni; se
$\mathcal{A}$ è continuo, si tratta di un'ottimizzazione non convessa in
$\mathbb{R}^n$, impraticabile *online*.

Gli approcci che conservano l’$\arg\max$ lo rendono trattabile in due modi. Il
primo restringe $Q$ a una forma quadratica nell'azione, per la quale il
massimo si scrive in forma chiusa (NAF {cite}`gu2016continuous`); il secondo
cerca il massimo per campionamento, con il *cross-entropy method* (QT-Opt
{cite}`kalashnikov2018qtopt`). Discretizzare ciascuna delle $n$ componenti in
$k$ valori, invece, produce $k^n$ azioni da esaminare, un numero che cresce
esponenzialmente con il numero delle componenti.

La strada più seguita è un'altra: [approssimare quel massimo con una policy
parametrica $\boldsymbol{\mu}_\theta(s)$ che restituisce direttamente
l'azione]{.pt-matita}, addestrata in modo che $\boldsymbol{\mu}_\theta(s)
\approx \arg\max_{\mathbf{a}} Q(s,\mathbf{a})$. Vogliamo inoltre un metodo
*off-policy*, che riusi un buffer di esperienze passate come DQN
{cite}`mnih2015human`, così da usare i campioni in modo efficiente
{cite}`sutton2018reinforcement`.

`````

## DDPG: un attore deterministico guidato dal critico

Il primo algoritmo che unisce i due pregi, cioè azioni continue e riuso delle
esperienze, usando reti profonde su compiti di controllo con molti gradi di
libertà, è **DDPG** (*Deep Deterministic Policy Gradient*), presentato da
Lillicrap e colleghi di DeepMind nel 2016 {cite}`lillicrap2016continuous`. Lo
schema actor-critic con policy deterministica esisteva già, anche con reti
neurali piccole; [il contributo di DDPG è averlo reso stabile su reti profonde,
applicandogli gli accorgimenti di DQN]{.pt-matita}.

DDPG usa due reti che collaborano. L’attore riceve lo stato e propone
un'azione precisa: la spinta da dare, un numero per ciascun motore, e non una
distribuzione di probabilità sulle azioni possibili, come facevano i metodi a
gradiente di policy. In altri termini la policy è deterministica: nello stesso
stato produce sempre la stessa azione, senza estrazioni casuali, e da qui viene
la seconda D della sigla.

Il critico è la rete che in DQN stima il valore delle azioni, con una modifica:
oltre allo stato riceve in ingresso *anche* l'azione proposta, e restituisce un
solo numero, il valore di quell'azione.

Anche l'addestramento del critico è quello di DQN: la stima si avvicina a un
bersaglio, cioè al valore che quell'azione dovrebbe avere secondo le stime
correnti. Il bersaglio si calcola con copie delle due reti, le reti-target,
perché un bersaglio che si sposta insieme alla stima che lo insegue non viene
mai raggiunto. A differenza di DQN, che le ricopia di tanto in tanto, DDPG le
avvicina a ogni passo alle reti in addestramento, ma di pochissimo. L'attore,
a sua volta, impara a proporre le azioni a cui il critico assegna il valore
più alto.

`````{tab} Elementare

Come fa l'attore a "sapere" in quale direzione correggere la forza? I voti del
critico formano un paesaggio di colline: ogni azione possibile ha un'altezza,
che è il suo valore. L'attore si trova in un punto e vuole salire. Il critico,
oltre a dirgli a che altezza si trova, gli indica la *pendenza*: "da qui, se
spingi un po’ di più sul secondo giunto, sali".

L'attore fa un piccolo passo in quella direzione e, un passo dopo l'altro,
arriva in cima alla collina su cui si trova: invece di provare tutte le azioni
una per una, a tentoni, segue la pendenza.

La pendenza, però, indica da che parte si sale a partire dal punto in cui ci si
trova, non dove sta la vetta più alta del paesaggio. Se una collina più alta
comincia dall'altra parte della valle, salendo non la si raggiunge: per
arrivarci bisognerebbe prima scendere, e la pendenza indica sempre di salire.

Per non limitarsi a ciò che già conosce, l'attore aggiunge alle sue azioni un
po’ di rumore casuale: piccole spinte imprevedibili che gli fanno provare
varianti nuove. È l'equivalente continuo della regola «ogni tanto scegli a caso
invece di prendere l'azione migliore», con cui esplorava il
{doc}`Q-learning </ReinforcementLearning/q-learning>`.

L'attore, infine, misura le pendenze nei punti ripresi dal quaderno, cioè nei
punti in cui si trovava quando agiva in un altro modo, e non in quelli in cui
passa adesso. Il calcolo esatto richiederebbe le pendenze nei punti di oggi; si
usano invece i punti di ieri, perché sono già annotati sul quaderno, e ci si
accontenta di una direzione buona invece che esatta. Funziona bene, ma nessun
calcolo lo garantisce: è una scelta pratica.

`````

`````{tab} Superiore

In simboli, l'attore è una policy deterministica $\boldsymbol{\mu}_\theta(s)$,
che restituisce direttamente il vettore delle azioni invece di una
distribuzione su di esse, e il critico è $Q_\phi(s,\mathbf{a})$, che riceve
l'azione fra gli ingressi. L'obiettivo da massimizzare è il ritorno atteso di
$\boldsymbol{\mu}_\theta$, e il **teorema del gradiente deterministico di
policy** (*deterministic policy gradient theorem*)
{cite}`silver2014deterministic` ne esprime il gradiente come
$\mathbb{E}_{s\sim\rho^{\mu}}\big[\nabla_{\mathbf{a}} Q^{\mu}(s,\mathbf{a})
\big|_{\mathbf{a}=\boldsymbol{\mu}_\theta(s)}
\nabla_\theta\boldsymbol{\mu}_\theta(s)\big]$,
con $\rho^\mu$ la distribuzione scontata degli stati che
$\boldsymbol{\mu}_\theta$ visita e $Q^\mu$ il suo valore vero. Come nel
teorema del gradiente di policy stocastico, la dipendenza degli stati visitati
da $\theta$ non va derivata.

DDPG sostituisce $Q^\mu$ con il critico e $\rho^\mu$ con il buffer, e
sull'obiettivo surrogato che ne risulta, $\hat J(\theta)=
\mathbb{E}_{s\sim\mathcal{D}}[Q_\phi(s,\boldsymbol{\mu}_\theta(s))]$, la regola
della catena dà:

$$
\nabla_\theta \hat J(\theta) =
\mathbb{E}_{s\sim \mathcal{D}}\Big[\,
\nabla_{\mathbf{a}} Q_\phi(s,\mathbf{a})
\big|_{\mathbf{a}=\boldsymbol{\mu}_\theta(s)}\;
\nabla_\theta \boldsymbol{\mu}_\theta(s)
\,\Big].
$$

Il primo fattore, $\nabla_{\mathbf{a}} Q_\phi$, è il gradiente del critico
*rispetto all'azione*, e indica come modificare $\mathbf{a}$ per aumentare il
valore. Il secondo, $\nabla_\theta \boldsymbol{\mu}_\theta$, trasmette quella
direzione ai parametri dell'attore.

Osserviamo però che uno dei passaggi, la sostituzione degli stati visitati con
quelli del buffer, è un'approssimazione e non un'uguaglianza. Il teorema vale
infatti per stati distribuiti secondo $\rho^\mu$, cioè secondo la policy
corrente; usare al loro posto gli stati della memoria di replay,
$s\sim\mathcal{D}$, raccolti da policy precedenti, rende DDPG *off-policy*, e
così facendo omette un termine del gradiente. Questa approssimazione funziona,
ma non discende dalla regola della catena: è una scelta, la stessa della
maggior parte dei metodi actor-critic off-policy.

Il critico si addestra sul bersaglio di Bellman

$$
y = r + \gamma\, Q_{\phi'}\!\big(s', \boldsymbol{\mu}_{\theta'}(s')\big),
$$

dove $\phi'$ e $\theta'$ sono i parametri delle reti-target, che seguono le
reti in addestramento con uno scorrimento lento (*Polyak averaging*):
$\phi' \leftarrow \tau\phi + (1-\tau)\phi'$, con $\tau\ll 1$ (questo $\tau$ è
un numero, il peso dello scorrimento, e non ha niente a che vedere con la
traiettoria $\tau$ del gradiente di policy).

Per esplorare, durante la raccolta delle esperienze si aggiunge rumore
all'azione: $\mathbf{a} = \boldsymbol{\mu}_\theta(s) + \boldsymbol{\epsilon}$.
Nell'articolo originale $\boldsymbol{\epsilon}$ è un processo di
Ornstein-Uhlenbeck (un rumore correlato nel tempo, utile nei sistemi con
inerzia). Fujimoto e colleghi, tuttavia, non trovano alcun vantaggio nel rumore
correlato, e per loro basta un semplice rumore gaussiano indipendente
{cite}`fujimoto2018addressing`.

`````

## Perché DDPG è fragile

DDPG funziona, ma è fragile, e due problemi ne compromettono la stabilità. Il
primo è la sovrastima del valore, lo stesso difetto di cui soffriva DQN. Il
critico commette errori di stima sia per eccesso sia per difetto, e [l'attore,
addestrato a cercare le azioni a cui il critico dà il valore più alto, finisce
proprio dove il critico ha sbagliato *per eccesso*]{.pt-matita}. In questo modo
l'addestramento seleziona gli errori ottimistici, li amplifica e li reimmette
nel bersaglio che il critico insegue, dove tendono ad accumularsi.

Il secondo è l’ipersensibilità agli iperparametri, cioè ai valori che si
fissano prima di cominciare e che l'agente non impara: la velocità con cui le
reti si correggono, la quantità di rumore da aggiungere, la dimensione delle
reti. Modificarne uno di poco può fare la differenza fra un agente che impara a
camminare e uno che cade a terra. In realtà non serve nemmeno modificarlo:
anche ripetendo lo stesso addestramento con un seme casuale diverso, e senza
cambiare nient'altro, si possono ottenere risultati molto diversi. Lo hanno
misurato Henderson e colleghi confrontando DDPG, TRPO, PPO e ACKTR: a parità
di tutto il resto, gruppi di semi diversi producono curve di apprendimento
statisticamente diverse {cite}`henderson2018deep`.

## TD3: tre correzioni chirurgiche

Nel 2018 Scott Fujimoto, Herke van Hoof e David Meger analizzano questi difetti
e propongono **TD3** (*Twin Delayed DDPG*) {cite}`fujimoto2018addressing`. Si
noti che la sigla «TD» non ha niente a che vedere con le differenze temporali
(*temporal difference*) del Q-learning: sta per *Twin Delayed*, «gemello e
ritardato», e i due aggettivi nominano già due dei tre accorgimenti. [TD3 è
DDPG con tre correzioni mirate, ciascuna rivolta a un difetto preciso, e non
un algoritmo nuovo]{.pt-matita}.

`````{tab} Elementare

Il primo accorgimento combatte l'ottimismo del giudice con *due* giudici invece
di uno, e ci si fida sempre del più prudente: per calcolare il voto di
riferimento si prende il minimo dei due voti. Così, se un giudice si è
illuso e ha dato un voto troppo alto, l'altro lo trattiene. È come far stimare
la propria casa da due agenti immobiliari e fidarsi di chi indica la cifra più
bassa: ci si illude di meno.

Vale però l'avvertenza già vista per il Double DQN. I due giudici non sono
indipendenti: hanno studiato sugli stessi dati e inseguito lo stesso
bersaglio, quindi tendono a illudersi insieme. Il minimo attenua il difetto
senza eliminarlo, e semmai lo sposta: al posto di un voto un po’ troppo alto se
ne prende uno un po’ troppo basso.

Il secondo accorgimento rallenta l'attore: i giudici si aggiornano a ogni
passo, l'attore soltanto una volta ogni due. Prima che l'attore cambi
strategia è bene che i giudici abbiano le idee chiare, perché un attore che
segue giudici ancora confusi insegue bersagli sbagliati.

Il terzo accorgimento aggiunge un po’ di rumore all'azione usata per calcolare
il voto di riferimento, in modo che azioni quasi identiche ricevano voti quasi
identici. Così l'attore non può aggrapparsi a un picco stretto, e probabilmente
illusorio, nei voti del giudice.

In sintesi, dei due problemi di DDPG, i voti troppo ottimisti e la sensibilità
agli iperparametri, TD3 affronta il primo con i due giudici. Il
rumore sul voto di riferimento e l'attore aggiornato più di rado curano un
terzo problema, l'instabilità: voti di riferimento che cambiano troppo fra
azioni quasi identiche, e un attore che insegue giudizi ancora acerbi. Sulla
sensibilità agli iperparametri TD3 non promette niente: l'addestramento è meno
nervoso, e quindi se ne soffre meno, ma il problema resta.

`````

`````{tab} Superiore

**(a) Clipped double-Q.** Si mantengono due critici $Q_{\phi_1}, Q_{\phi_2}$,
addestrati sullo stesso bersaglio, che si costruisce con il *minimo* delle due
reti-target:

$$
y = r + \gamma \min_{i=1,2} Q_{\phi'_i}\!\big(s', \tilde{\mathbf{a}}'\big),
$$

dove $\tilde{\mathbf{a}}'$ è l'azione dell'attore-target *sfumata dal rumore*
secondo il *target policy smoothing*.

Il minimo introduce un bias *pessimista* che compensa la sovrastima: poiché nel
bersaglio si propaga il più piccolo dei due errori, il valore tende a non
gonfiarsi. Vale però l'avvertenza già vista per il Double DQN: i due critici
sono addestrati sullo stesso bersaglio e sugli stessi dati, quindi i loro
errori sono correlati. Il minimo di due stime correlate non elimina il bias, ma
lo sposta, e in genere sostituisce una sovrastima con una moderata sottostima.
È un correttivo che funziona in pratica, non una soluzione del problema.

**(b) Delayed policy updates.** L'attore e le reti-target si aggiornano una
volta ogni $d$ passi del critico (tipicamente $d=2$). Aggiornare l'attore meno
spesso fa sì che ogni suo aggiornamento usi una stima del valore con varianza
più bassa, ed evita che l'attore insegua stime ancora immature.
Si noti che l'attore sale lungo il gradiente del solo $Q_{\phi_1}$, e
non lungo quello del minimo dei due critici.

**(c) Target policy smoothing.** L'azione dell'attore-target viene
regolarizzata con un rumore troncato,

$$
\tilde{\mathbf{a}}' = \boldsymbol{\mu}_{\theta'}(s') + \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim
\operatorname{clip}\big(\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I}),
\,-c,\,c\big),
$$

dove $\sigma$ è l'ampiezza del rumore e $c$ la soglia oltre la quale il rumore
viene troncato (nell'articolo $\sigma = 0{,}2$ e $c = 0{,}5$;
nell'implementazione degli autori l'azione così ottenuta viene anche riportata
nell'intervallo delle azioni ammesse). Così il bersaglio è liscio rispetto
all'azione, e l'attore non può sfruttare picchi acuti ed erronei nella
superficie del critico.

In definitiva, dei due problemi di DDPG, TD3 affronta direttamente la
sovrastima, con il clipped double-Q, mentre il target smoothing e il *delayed
policy update* riducono la varianza del bersaglio e l'instabilità dovuta a
stime del critico ancora immature. Sull'ipersensibilità agli iperparametri,
invece, TD3 non offre garanzie: ne attenua i sintomi perché l'addestramento
procede in modo più regolare, ma il problema non è risolto alla radice.

`````

## SAC: esplorare restando il più imprevedibile possibile

Quasi contemporaneamente a TD3, Tuomas Haarnoja e colleghi propongono un
approccio diverso, **SAC** (*Soft Actor-Critic*) {cite}`haarnoja2018soft`. In
SAC l'attore torna stocastico: invece di una sola spinta restituisce una
distribuzione di probabilità sulle azioni possibili, da cui estrae l'azione da
eseguire. Cambia anche l'obiettivo stesso dell'apprendimento, ed è a questo
che allude il *soft* del nome: dove prima l'agente si concentrava interamente
sull'azione migliore, ora mantiene aperte più alternative.

`````{tab} Elementare

Chi va al lavoro sempre per la stessa strada, perché quella "funziona", non
scopre la scorciatoia: si è fissato sulla prima strada che andava bene, e se
quella strada era soltanto mediocre non lo saprà mai.

SAC cambia ciò che si chiede all'agente: non soltanto "massimizza il premio", ma
"massimizza il premio *restando il più imprevedibile possibile*". [A parità di
ricompensa attesa, preferisce la condotta più varia, quella che mantiene aperte
più opzioni]{.pt-matita}. Un pendolare che ogni tanto cambia percorso, senza
perdere troppo tempo, è pronto a cogliere la strada migliore quando si
presenta.

Quanto conti la varietà si regola con una manopola, la "temperatura": se è
alta l'agente esplora molto, se è bassa si concentra sul premio. Il nome viene
dalla fisica: più la temperatura è alta, più gli
elementi di un sistema si agitano e si mescolano; più è bassa, più tutto si
assesta in un'unica configurazione.

Di solito nessuno gira la manopola a mano. All'inizio si promette un minimo
di varietà sotto il quale non si vuole scendere, e poi è l'algoritmo a girare
la manopola per mantenere la promessa: se le scelte dell'agente si
stanno restringendo, la temperatura sale; se l'agente varia più di quanto la
promessa richieda, scende, e il premio torna a contare di più.

Resta una difficoltà pratica, che riguarda il modo di correggere l'attore.
L'attore di DDPG si faceva indicare la direzione e spostava l'azione di un
piccolo passo; il pendolare, invece, estrae a sorte la strada del giorno, e
due giornate identiche gli danno percorsi diversi. La domanda "sarebbe andata
meglio allungando un po’ la deviazione dalla strada solita?" non ha risposta,
perché fra una
giornata e l'altra è cambiata anche l'estrazione.

Il rimedio è tenere il caso fuori dalla regola: il pendolare estrae prima un
numero da un sacchetto, poi applica la sua regola a quel numero e ne ricava il
percorso del giorno. Con il numero tenuto fermo la domanda ha una risposta, e
la regola si può correggere nella direzione giusta.

C'è poi un tetto alla deviazione, perché oltre una certa lunghezza si arriva
tardi. La regola schiaccia sotto il tetto qualunque numero riceva, e i numeri
grandi finiscono tutti a ridosso del limite: due numeri molto diversi, se sono
tutti e due grandi, danno quasi la stessa deviazione lunga. Il pendolare sembra
allora più vario di quanto sia, perché i numeri estratti dal sacchetto sono
vari, ma i percorsi no.

Di conseguenza, chi misura la varietà sui numeri, invece che sui percorsi, gira
la manopola della temperatura in base a un valore falso, e compromette lo scopo
per cui SAC è stato ideato. Per evitarlo serve una correzione in più: dalla
misura si toglie la varietà che il tetto ha schiacciato, e si torna a misurare
quella dei percorsi.

`````

`````{tab} Superiore

SAC ottimizza l'obiettivo di **massima entropia**, che somma al ritorno
l'entropia della policy in ogni stato,

$$
J(\pi) = \sum_{t=0}^{T} \mathbb{E}\Big[\, r_t + \alpha\,
\mathcal{H}\big(\pi(\cdot\mid s_t)\big)\Big],
\qquad
\mathcal{H}\big(\pi(\cdot\mid s)\big) = -\,\mathbb{E}_{a\sim\pi}\big[\log
\pi(a\mid s)\big].
$$

Il coefficiente $\alpha>0$ è la temperatura, che stabilisce quanto conta
l'esplorazione rispetto allo sfruttamento. L'entropia $\mathcal{H}$ è massima
quando la policy è il più possibile casuale, per cui [massimizzarla spinge
l'agente a non collassare prematuramente su un'unica azione]{.pt-matita}, a
vantaggio dell'esplorazione e della robustezza.

Il critico impara un *soft* Q-value con bersaglio

$$
y = r + \gamma\Big(\min_{i=1,2} Q_{\phi'_i}(s', \mathbf{a}') - \alpha \log
\pi_\theta(\mathbf{a}'\mid s')\Big),
\qquad \mathbf{a}' \sim \pi_\theta(\cdot\mid s'),
$$

che, come in TD3, usa il minimo dei due critici, e in più contiene il termine
di entropia $-\alpha\log\pi_\theta$.

Per addestrare l'attore, il gradiente deve attraversare il campionamento
dell'azione, e un campionamento, così com'è, ne interrompe il flusso. La
soluzione è la **riparametrizzazione**: l'azione si scrive come funzione
deterministica di un rumore esterno,

$$
\mathbf{u} = \boldsymbol{\mu}_\theta(s) +
\boldsymbol{\sigma}_\theta(s) \odot \boldsymbol{\epsilon},
\qquad \mathbf{a} = \tanh(\mathbf{u}),
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

così tutta la casualità è confinata in $\boldsymbol{\epsilon}$, e il gradiente
scorre attraverso $\boldsymbol{\mu}_\theta$ e $\boldsymbol{\sigma}_\theta$, che
qui sono la media e la deviazione standard della gaussiana e non più, come in
DDPG, l'intera policy. È lo stesso accorgimento con cui si addestra il VAE, che
si ricava nella {doc}`sezione sul salto probabilistico
</ModelliLatenti/il-salto-probabilistico>`.

La $\tanh$ comprime l'azione nell'intervallo ammesso, ma modifica la densità
di probabilità; per questo nel $\log\pi_\theta$ va sottratto il termine di
correzione $\sum_j \log\big(1-\tanh^2(u_j)\big)$, dove $\mathbf{u}$ è l'azione
prima della compressione. Omettere questa correzione è l'errore
d'implementazione tipico di SAC, e falsa il calcolo dell'entropia, cioè
proprio del termine che l'algoritmo deve regolare.

Nella versione matura di SAC {cite}`haarnoja2018applications` la temperatura
$\alpha$ non si fissa a mano: si regola da sola, attraverso il problema
vincolato che chiede all'entropia media della policy di non scendere sotto un
valore-obiettivo $\mathcal{H}_0$ (di solito $-n$, l'opposto della dimensione
dell'azione). Dal problema duale si ricava una discesa del gradiente su
$\alpha$, con perdita
$\mathcal{L}(\alpha) = \mathbb{E}_{s\sim\mathcal{D},\,\mathbf{a}\sim\pi_\theta}
\big[-\alpha\,(\log\pi_\theta(\mathbf{a}\mid s) + \mathcal{H}_0)\big]$, che
alza $\alpha$ quando l'entropia scende sotto la soglia e la abbassa quando la
supera. L'attore, nel frattempo, minimizza
$\mathbb{E}_{s\sim\mathcal{D},\,\boldsymbol{\epsilon}}\big[\alpha\log
\pi_\theta(\mathbf{a}_\theta\mid s) - \min_{i=1,2}Q_{\phi_i}(s,
\mathbf{a}_\theta)\big]$, con $\mathbf{a}_\theta$ l'azione
riparametrizzata.

Le garanzie teoriche di SAC sono poche. Nel caso tabellare, con
$|\mathcal{A}|$ finito, l'alternanza di valutazione e miglioramento *soft*
della policy converge alla policy ottima di massima entropia fra quelle della
famiglia considerata {cite}`haarnoja2018soft`. Con azioni continue e reti
neurali questa garanzia manca, e il vantaggio di SAC su DDPG è empirico: gli
autori lo trovano più stabile, con risultati simili fra semi diversi.

Nella prima versione l'iperparametro da calibrare con più cura era la scala
delle ricompense, che equivale a scegliere la temperatura; la regolazione
automatica della temperatura rende superfluo questo passaggio. La quantità di
esplorazione, così, smette di essere un parametro da indovinare a mano e
diventa una conseguenza dell'obiettivo, e questo spiega la
fortuna del metodo.

`````

## Lo scheletro dell'aggiornamento, in PyTorch

I tre algoritmi condividono lo stesso ciclo off-policy: si estrae un minibatch
di esperienze passate dalla memoria di replay, si aggiorna il critico verso il
suo bersaglio e l'attore verso l'azione a cui il critico assegna il valore più
alto. Ecco la parte essenziale dell'aggiornamento nella variante DDPG. TD3
aggiunge il secondo critico e il rumore sul bersaglio. SAC aggiunge la
ricompensa per la varietà, che in termini tecnici è l’entropia della policy,
cioè quanto le sue scelte restano imprevedibili; il suo peso lo stabilisce la
temperatura.

```{code-block} python
:class: pt-non-eseguibile

import torch
import torch.nn.functional as F

# reti gia definite: attore mu(s), critico q_net(s, a) e le loro copie target
# ottimizzatori: opt_critico (parametri di q_net), opt_attore (parametri di mu)
# minibatch dal replay buffer, come in DQN: tensori s, a, r, s_next, fine

# --- bersaglio di Bellman: non si deriva, usa le reti target ---
with torch.no_grad():
    a_next = mu_target(s_next)                     # azione greedy dell'attore target
    q_next = q_target(s_next, a_next).squeeze(-1)  # Q^-(s', mu^-(s')): (B,)
    y = r + gamma * q_next * (1 - fine)            # (B,): se finisce, solo r

# --- aggiornamento del critico: avvicina Q(s, a) al bersaglio ---
q = q_net(s, a).squeeze(-1)                   # Q delle azioni eseguite: (B,)
# ATTENZIONE alla forma: q e y devono essere entrambi (B,). Se si schiaccia solo
# uno dei due, il broadcasting porta il confronto a (B, B): mse_loss non solleva
# niente, stampa un UserWarning e minimizza la loss sbagliata. Chi non legge i
# warning non se ne accorge: e' l'errore piu' comune nelle implementazioni di
# DDPG.
perdita_critico = F.mse_loss(q, y)
opt_critico.zero_grad()
perdita_critico.backward()
opt_critico.step()

# --- aggiornamento dell'attore: sali lungo il gradiente del critico ---
perdita_attore = -q_net(s, mu(s)).mean()           # massimizza Q(s, mu(s))
opt_attore.zero_grad()
perdita_attore.backward()                          # il gradiente scorre da Q dentro mu
opt_attore.step()

# --- aggiornamento morbido (Polyak) delle reti target ---
with torch.no_grad():
    for p, p_t in zip(q_net.parameters(), q_target.parameters()):
        p_t.mul_(1 - tau).add_(tau * p)
    for p, p_t in zip(mu.parameters(), mu_target.parameters()):
        p_t.mul_(1 - tau).add_(tau * p)
```

Nella `perdita_attore` basta il segno meno: l'ottimizzatore minimizza, e
minimizzare $-Q_\phi(s,\boldsymbol{\mu}_\theta(s))$ equivale a far crescere il
valore che il critico assegna all'azione dell'attore. La retropropagazione
parte da quel valore, attraversa il critico, raggiunge l'azione e prosegue nei
parametri dell'attore: è la regola della catena del gradiente deterministico
di policy, calcolata dalla libreria. Per questo [il critico non dice soltanto
*quanto vale* l'azione, ma anche *da che parte* spostarla per aumentarne il
valore]{.pt-matita}.

## Onestà sui limiti

Questi tre metodi riusano ogni esperienza più volte, estraendola dalla memoria
di replay, e quindi imparano con molte meno prove nel mondo: un vantaggio
decisivo quando ogni tentativo logora un robot vero. Per contro
l'addestramento è più delicato da mettere a punto che con PPO, perché oltre agli
iperparametri della rete contano il rapporto fra aggiornamenti e passi di
raccolta, la scala delle ricompense e il rumore di esplorazione. Dei tre, DDPG
è il più fragile; TD3 e SAC lo sono meno.

Dove i campioni sono facili da raccogliere, invece, questo vantaggio conta
meno: con migliaia di robot simulati in parallelo si ricorre spesso a PPO, che
consuma subito l'intera esperienza raccolta. Rudin e colleghi, ad esempio,
hanno insegnato così a camminare a un robot a quattro zampe, con migliaia di
copie simulate che si esercitavano insieme: in meno di quattro minuti di tempo
reale su terreno piano, e in venti su un terreno accidentato
{cite}`rudin2022learning`. Non esiste quindi un vincitore assoluto: [la scelta
dipende da quanto costa una prova e da quanta cura si può dedicare alla messa
a punto]{.pt-matita}.

C'è poi un limite che nessuno di questi algoritmi risolve: il **sim-to-real
gap**, lo scarto fra simulazione e mondo fisico. Addestrare un robot
direttamente nel mondo fisico è lento e rischioso, per cui quasi sempre
l'apprendimento avviene in simulazione, dove le prove sono illimitate e le
cadute non rompono nulla. Il simulatore, però, non è la realtà: non riproduce
mai del tutto gli attriti, i ritardi dei motori, i giochi meccanici e il
rumore dei sensori. Di conseguenza, una strategia perfetta nel simulatore può
inciampare al primo passo reale.

Colmare questo scarto (con la randomizzazione dei parametri fisici, la
calibrazione, l'adattamento sul campo) è un problema di ricerca ancora aperto,
e mostra che l'algoritmo di controllo è soltanto una parte del percorso che
porta un robot a muoversi nel mondo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Nel controllo continuo l'azione è una quantità da dosare (quanta forza dare a
  ciascun motore), non una voce da scegliere in un menu: il menu avrebbe
  infinite righe, e scorrerle tutte, come fa DQN, è impossibile. La soluzione
  è affiancare al giudice che assegna i voti un attore che propone
  direttamente l'azione; al giudice resta il compito di dire se l'azione è
  buona e in quale direzione correggerla.
- DDPG insegna all'attore a seguire la *pendenza* indicata dal critico, come
  chi sale una collina un passo dopo l'altro invece che a tentoni. Da DQN
  eredita il quaderno delle esperienze passate e le reti-target, copie delle
  reti che qui si aggiornano a piccoli passi, ed esplora aggiungendo un po’ di
  rumore casuale alle proprie azioni.
- DDPG si lascia illudere dai voti troppo alti ed è molto sensibile agli
  iperparametri. TD3 aggiunge tre accorgimenti: due giudici invece di uno, dei
  quali conta il più prudente; un attore che cambia strategia una volta ogni
  due aggiornamenti dei giudici; un voto di riferimento sfumato con un po’ di
  rumore, perché l'attore non si aggrappi a un picco stretto e probabilmente
  illusorio. I voti si gonfiano meno; la sensibilità agli iperparametri si
  attenua, ma resta.
- SAC cambia l'obiettivo: cerca il premio più alto *restando il più
  imprevedibile possibile*, come il pendolare che ogni tanto cambia strada e
  per questo scopre la scorciatoia. Il peso della varietà si regola con una
  manopola, e di solito è l'algoritmo stesso a girarla, per mantenere una
  promessa di varietà minima fissata all'inizio.
- Riusare le esperienze già vissute permette di imparare con molti meno
  tentativi (un vantaggio decisivo quando ogni prova logora un robot vero), ma
  rende l'addestramento più delicato da regolare rispetto a PPO. Resta poi lo
  scarto fra simulatore e mondo fisico: una strategia perfetta in simulazione
  può inciampare al primo passo reale.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Nel controllo continuo l'azione è un vettore reale, e l’`argmax` di DQN
  diventa intrattabile. La soluzione è un attore $\boldsymbol{\mu}_\theta(s)$
  che propone l'azione e un critico $Q_\phi(s,\mathbf{a})$ che la valuta, in
  uno schema off-policy.
- DDPG addestra l'attore deterministico con il *deterministic policy gradient*
  (il gradiente del critico rispetto all'azione), riusando la memoria di
  replay e le reti-target di DQN, ed esplora aggiungendo rumore all'azione.
- TD3 attenua la sovrastima di DDPG con i *twin critics* (il minimo dei due
  $Q$); con il *target policy smoothing* e i *delayed policy updates* riduce la
  varianza del bersaglio ed evita che l'attore insegua stime ancora immature.
  Sull'ipersensibilità agli iperparametri non offre garanzie.
- SAC adotta un attore stocastico e l'obiettivo di massima entropia (la
  ricompensa più l'entropia, pesata da una temperatura $\alpha$ spesso regolata
  automaticamente con un vincolo di entropia media minima). Esplora meglio, è
  efficiente nell'uso dei campioni ed è empiricamente più stabile di DDPG; la
  convergenza è garantita solo nel caso tabellare.
- Un metodo off-policy usa i campioni in modo efficiente, ma è meno stabile di
  PPO; e resta il sim-to-real gap, lo scarto fra simulazione e mondo
  fisico.
```
`````
