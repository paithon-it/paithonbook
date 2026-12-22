---
titolo_ricerca: "Physics-informed neural networks: la fisica nella loss"
descrizione: "Che cosa sono le PINN: reti neurali che imparano la soluzione di
  un'equazione differenziale, con la legge fisica dentro la funzione di
  perdita."
---
# Physics-Informed Neural Networks

```{image} ../figures/aperture/pinn.png
:class: pt-apertura only-light
:width: 100%
:alt: Un cannocchiale su un treppiede puntato verso il cielo, con un'orbita che finisce su un piccolo pianeta.
```

```{image} ../figures/aperture/pinn-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un cannocchiale su un treppiede puntato verso il cielo, con un'orbita che finisce su un piccolo pianeta.
```

La notte del 23 settembre 1846 l'astronomo Johann Galle punta il telescopio
dell'Osservatorio di Berlino verso un punto preciso del cielo, indicato in una
lettera arrivata quel giorno da Parigi. Il mittente, Urbain Le Verrier, non ha
mai osservato quel punto: lo ha *calcolato*. Per mesi ha applicato le leggi di
Newton alle irregolarità dell'orbita di Urano, fino a concludere che a
perturbarla doveva essere un pianeta sconosciuto. Nettuno compare a meno di un
grado dalla posizione prevista. Resterà celebre il commento di François Arago:
Le Verrier ha scoperto un pianeta «sulla punta della penna».

Per quasi due secoli la scienza ha proceduto in questo modo: ha scritto le
leggi della natura sotto forma di equazioni differenziali (regole compatte su
come cambiano le cose) e le ha risolte, a mano finché è stato possibile e poi
al computer. Alla base delle previsioni del tempo, del progetto di un'ala e di
quello di un reattore nucleare c'è sempre un'equazione.

Il machine learning visto finora ha seguito quasi sempre la strada opposta:
poche ipotesi sul fenomeno, molti dati e una rete che ne ricava le regolarità.
Nel {doc}`capitolo sulle serie temporali </SerieTemporali/forecasting-neurale>`
una sola rete ha imparato a prevedere la domanda di milioni di prodotti. Questa
strada funziona quando i dati abbondano e nessuno conosce le leggi del
fenomeno: nessuna equazione descrive lo spam, e infatti i filtri contro lo spam
si sono costruiti imparando dai dati.

In molti problemi fisici la situazione è rovesciata: le leggi sono note con
buona approssimazione, mentre scarseggiano i dati, perché misurare è difficile.
Una sonda calata sul fondo del mare, un sensore inserito in un'arteria, un
prototipo collocato in una galleria del vento forniscono poche misure, e
nessuna dà il valore vero. Ogni strumento aggiunge un errore casuale, un po’
sopra o un po’ sotto, e le misure affette da questo errore si dicono rumorose.
Viene allora da chiedersi se si possano usare *entrambi*, le leggi e i dati.

In questo capitolo vediamo come si uniscono le due strade. Partiamo da che cosa
dice un'equazione differenziale e da come la risolvono i metodi classici; poi
addestriamo una rete a rispettare l'equazione e vediamo che cosa se ne ricava;
infine esaminiamo con onestà in quali casi il metodo conviene e in quali no.

## Una regola che dice come cambiano le cose

Un'equazione differenziale descrive un fenomeno in un modo che sorprende: non
dice mai *quanto vale* la grandezza che ci interessa, ma soltanto *di quanto
sta cambiando*. Sembra un'informazione molto povera, eppure [per ricostruire
l'intera storia basta]{.pt-matita}.

`````{tab} Elementare

Posa una tazza di caffè bollente sulla scrivania. Nessuno sa prevedere a mente
quale temperatura avrà il caffè fra dieci minuti, ma tutti conosciamo la regola
con cui si raffredda: tanto più in fretta quanto più è caldo rispetto alla
stanza. Quando scotta si raffredda rapidamente, quando è tiepido lentamente, e
smette di raffreddarsi quando ha raggiunto la temperatura dell'aria intorno.

Con questa sola regola si può calcolare la temperatura del caffè minuto per
minuto. Supponi che il caffè sia a 80 °C, che la stanza sia a 20 °C e che ogni
minuto il caffè perda un decimo della differenza fra le due temperature.
All'inizio la differenza è 60, quindi nel primo minuto il caffè scende di 6
gradi, fino a 74 °C. A quel punto la differenza è 54, il caffè perde 5,4 gradi
e arriva a 68,6 °C; dopo un altro minuto è a 63,7 °C, e così via. Messe una
dopo l'altra, queste temperature formano una curva ripida all'inizio e sempre
più piatta.

Un'equazione differenziale è proprio questo: una regola sul cambiamento che, a
partire da una condizione iniziale (80 °C al minuto zero), determina tutto il
futuro. Le curve che obbediscono alla regola sono infinite, una per ogni
temperatura da cui il caffè può partire, e l'80 sceglie fra tutte quella del
nostro caffè. Per le regole semplici come questa si sa dimostrare che un valore
di partenza individua sempre una storia sola; per certe regole più difficili,
come quelle dei fluidi, la questione è ancora aperta. Anche le leggi di Newton
che Le Verrier applicava sono regole del tipo semplice: invece di un caffè che
si raffredda, descrivono un pianeta che si muove attratto dalla gravità, e per
partire hanno bisogno di due dati, la posizione e la velocità iniziali.

Quel calcolo minuto per minuto è il metodo classico: dagli anni Cinquanta i
computer risolvono così le equazioni differenziali, avanzando a piccoli passi
lungo una fitta rete di punti. Questa rete di punti si chiama **griglia**, e il
programma che esegue il calcolo sulla griglia si chiama **solutore**
(*solver*). Per il caffè i punti della griglia sono istanti, uno ogni minuto.
Per una sbarra di ferro scaldata a un'estremità sono anche posizioni lungo la
sbarra, perché lì la temperatura cambia da un punto all'altro oltre che da un
istante all'altro. Più i punti sono fitti, più il risultato è preciso: con
passi brevissimi, dopo tre minuti il caffè risulterebbe a 64,4 °C e non a 63,7,
perché la differenza con la stanza si riduce anche durante ogni minuto. Con i
punti, però, aumentano i calcoli: noi ne abbiamo fatti tre a mano, un computer
ne fa miliardi.

La sbarra richiede anche un'altra informazione. Per il caffè bastava sapere da
dove si parte; per la sbarra bisogna sapere anche che cosa succede alle due
estremità, perché è lì che il calore entra o esce. Due sbarre che partono dalla
stessa temperatura, una con una fiamma sotto un'estremità e l'altra con un
blocco di ghiaccio all'estremità opposta, hanno due storie diverse. Queste
informazioni riguardano i bordi, e infatti si chiamano condizioni ai bordi o,
più spesso, **condizioni al contorno**.

Il metodo classico incontra due difficoltà. La prima è che la griglia va
costruita su misura per la forma dell'oggetto studiato, e costruirla è un
lavoro a sé. La seconda è che il numero di punti cresce in modo esplosivo
quando la risposta dipende da molte grandezze insieme (per la sbarra sono due,
il tempo e la posizione). Con dieci punti per ciascuna grandezza, una grandezza
sola richiede dieci punti, due grandezze ne richiedono cento, tre ne richiedono
mille: ogni grandezza in più moltiplica per dieci i calcoli da fare.

`````

`````{tab} Superiore

Consideriamo una tazza che si raffredda. La sua temperatura obbedisce alla
legge del raffreddamento di Newton, che è un’**equazione differenziale
ordinaria** (*ordinary differential equation*, ODE):

$$
\frac{du}{dt} = -k\,\big(u(t) - T_a\big), \qquad u(0) = u_0,
$$

dove $u(t)$ è la temperatura al tempo $t$, $T_a$ è la temperatura dell'ambiente
e $k>0$ è una costante che dipende dalla tazza e dal materiale. La **condizione
iniziale** $u(0)=u_0$ seleziona, fra le infinite soluzioni, quella del nostro
caffè, e il teorema di Cauchy-Lipschitz garantisce che ne selezioni una e una
sola quando il secondo membro è lipschitziano rispetto all'incognita (qui è
lineare). L'equazione si dice "ordinaria" perché l'incognita dipende da una
sola variabile; quando le variabili indipendenti sono più di una si parla di
**equazione alle derivate parziali** (*partial differential equation*, PDE).
L'esempio classico è l'equazione del calore per una sbarra,

$$
\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2},
$$

dove $u(x,t)$ è la temperatura nel punto $x$ al tempo $t$ e $\alpha$ è la
diffusività termica. Oltre alla condizione iniziale (il profilo a $t=0$)
servono le **condizioni al contorno** (*boundary conditions*), che prescrivono
che cosa accade agli estremi della sbarra. Per le PDE non esiste un teorema
generale di esistenza e unicità: la buona posizione si dimostra classe per
classe, e per le equazioni di Navier–Stokes in tre dimensioni l'esistenza
globale di soluzioni regolari è ancora un problema aperto, uno dei sette
problemi del millennio del Clay Mathematics Institute.

Pochissime equazioni ammettono soluzioni in forma chiusa, e le altre si
risolvono al computer, con la stessa logica dei {doc}`richiami di analisi
numerica </Matematica/analisi-numerica>`: là abbiamo accettato numeri a
precisione finita, qui si accetta di rappresentare il continuo con un insieme
finito di punti. Questo insieme è una **griglia** su $x$ e $t$, in cui le
derivate sono sostituite da **differenze finite**, rapporti incrementali con
passo piccolo ma non nullo.

In generale, più fitta è la griglia, migliore è l'approssimazione e più oneroso
il calcolo. Il costo diventa proibitivo quando le variabili indipendenti sono
molte, perché con $n$ nodi per variabile i nodi sono $n^d$ in $d$ variabili, e
il loro numero cresce esponenzialmente con la dimensione. Su una geometria
irregolare la difficoltà è di altra natura: i metodi agli elementi finiti e ai
volumi finiti la trattano benissimo, ma richiedono una griglia costruita su
misura, che è un lavoro a sé.

`````

## Una rete come candidata soluzione

Per unire i due approcci si usa una rete neurale $u_\theta$ come soluzione
candidata, e la si addestra a soddisfare due richieste insieme. La prima è che
passi vicino alle poche misure e alle condizioni di partenza, che dicono dove
la curva deve passare; la seconda è che rispetti l'equazione, che dice come la
curva deve comportarsi *dappertutto*. Sostituita nell'equazione, la rete
candidata lascia uno scarto fra i due membri, cioè fra la variazione che la
regola prescrive e quella che la curva ha davvero: questo scarto si chiama
**residuo** (*residual*). Per calcolarlo bastano il valore della rete e le sue
derivate (le pendenze) rispetto alle coordinate.

Su questo scarto si regge tutto il metodo. Di solito, per correggere una
risposta, bisogna conoscere quella giusta, e qui nessuno la conosce: è proprio
la soluzione che si sta cercando. Una legge fisica permette tuttavia di
correggerla, dato che sa dire se una risposta è *sbagliata* anche quando
nessuno sa dire quale sia quella giusta. Per questo [l'equazione può
prendere il posto dei dati come supervisione]{.pt-matita}.

A rilanciare questo approccio sono Maziar Raissi, Paris Perdikaris e George
Karniadakis, con due preprint del 2017 e l'articolo del 2019
{cite}`raissi2019physics`. Sono loro a dare a queste reti il nome diventato
celebre, **Physics-Informed Neural Networks** o PINN, cioè reti neurali
informate dalla fisica. L'idea, però, è più vecchia: una rete che si corregge
sul residuo di un'equazione compare già nel 1994 {cite}`dissanayake1994neural`,
ma per un quarto di secolo resta poco usata, perché le derivate della rete
andavano scritte a mano, caso per caso. Diventa praticabile quando le librerie
imparano a calcolare le derivate da sole.

`````{tab} Elementare

Hai tre letture del termometro, per giunta un po’ rumorose, e fra una lettura e
l'altra nessuna informazione: da questi soli dati bisogna ricavare l'intera
curva di raffreddamento del caffè. Una rete addestrata nel modo consueto
passerebbe vicino ai tre punti e nel resto del grafico inventerebbe: fra una
misura e l'altra potrebbe disegnare gobbe assurde, come un caffè che si
riscalda da solo. Una PINN, invece, fa giudicare la curva da due esaminatori.
Il primo, quello di ogni addestramento, controlla col righello che la curva
passi vicino alle misure e che al minuto zero valga gli 80 °C da cui il caffè
parte. Il secondo sceglie istanti
*a caso*, anche dove nessuno ha misurato niente, e in quegli istanti verifica
che la curva rispetti la regola. Questi istanti si chiamano **punti di
collocazione** (*collocation points*).

Il controllo del secondo esaminatore si può fare anche a mano. In uno degli
istanti scelti l'esaminatore guarda due cose: a quale altezza si trova la curva
e quanto sta scendendo. Se la curva segna 60 °C, la differenza con la stanza è
di 40 gradi, e la regola (un decimo della differenza al minuto) impone che in
quel momento la curva scenda di 4 gradi al minuto: quattro esatti, non uno e
non otto. Se invece la curva scende di uno soltanto, fra la discesa che ha e
quella richiesta c'è uno scarto di 3 gradi al minuto: è il residuo.
L'esaminatore assegna alla curva una penalità che cresce insieme a questo
scarto. Il «quanto sta scendendo» di una curva in un suo punto si chiama
pendenza: è come la ripidità di una strada misurata nel punto in cui ti trovi,
e non sull'intera salita.

Le penalità dei due esaminatori si sommano in un punteggio unico, la loss, la
stessa grandezza che si cerca di ridurre in ogni addestramento: per farla
diminuire, la rete modifica i suoi pesi, i numeri interni che l'addestramento
regola.

Siamo noi a decidere quanto conta ciascuno dei due esaminatori. Se ad esempio
il giudizio del secondo pesa dieci volte più di quello del primo, la curva,
dove misure e regola non vanno d'accordo, si allontana dalle misure pur di non
contraddire la regola, e le tre letture del termometro non contano quasi più.
Con il giusto equilibrio, dove ci sono dati decide soprattutto il righello,
dove non ce ne sono decide la fisica, e la curva ha molto meno spazio per
inventare. Un po’ di spazio, però, le resta: il secondo esaminatore controlla
soltanto gli istanti che ha scelto, e fra due di questi istanti la curva è
libera di fare una gobba che nessuno vede.

`````

`````{tab} Superiore

Sia $u_\theta(x,t)$ una rete neurale con parametri $\theta$ che riceve in
ingresso le coordinate $(x,t)$ e restituisce il valore della soluzione
candidata in quel punto. Per l'equazione del calore definiamo il residuo fisico

$$
r_\theta(x,t) = \frac{\partial u_\theta}{\partial t}
- \alpha \frac{\partial^2 u_\theta}{\partial x^2},
$$

che si annulla in tutti e soli i punti in cui la rete soddisfa l'equazione. La
loss è la somma di due termini:

$$
\mathcal{L}(\theta) =
\underbrace{\frac{1}{N_d} \sum_{i=1}^{N_d}
\big( u_\theta(x_i, t_i) - u_i \big)^2}_{\text{dati}}
\;+\;
\underbrace{\frac{\lambda}{N_c} \sum_{j=1}^{N_c}
r_\theta(x_j, t_j)^2}_{\text{fisica}},
$$

dove $(x_i, t_i, u_i)$ sono le $N_d$ misure disponibili, comprese le condizioni
iniziali e al contorno quando prescrivono il valore di $u$; i $(x_j, t_j)$ sono
$N_c$ **punti di collocazione** (*collocation points*) estratti a caso nel
dominio, senza alcuna griglia; $\lambda$ è il peso che bilancia i due termini.
Le derivate di $u_\theta$ rispetto agli *ingressi* si calcolano con la
differenziazione automatica, che applica a $x$ e $t$, anziché ai pesi, la
stessa regola della catena della backpropagation {cite}`rumelhart1986learning`.

In PyTorch queste derivate si ottengono con `torch.autograd.grad`
{cite}`paszke2019pytorch`, una chiamata per ogni ordine di derivazione: la
derivata seconda si ottiene derivando la prima. Le derivate sono esatte a meno
della precisione di macchina, senza differenze finite e senza un passo di
discretizzazione da scegliere.

Se i punti di collocazione sono estratti in modo uniforme, il termine di fisica
è una stima Monte Carlo della media di $r_\theta^2$ su tutto il dominio
spazio-temporale, e controlla $r_\theta$ soltanto nei punti di collocazione:
fra un punto e l'altro la rete resta libera. La formulazione si estende ad
altre equazioni senza cambiare procedura. Per un'equazione $\mathcal{N}[u] = 0$
con condizione al bordo $\mathcal{B}[u] = g$ ($\mathcal{B}$ è l'identità per
una condizione di Dirichlet e la derivata normale per una di Neumann, come un
flusso imposto agli estremi della sbarra) si aggiunge alla loss un termine per
ogni richiesta. Il residuo $\mathcal{N}[u_\theta]$ resta una composizione di
derivate della rete anche quando l'operatore non è lineare: per l'equazione di
Burgers è $\partial_t u_\theta + u_\theta\,\partial_x u_\theta -
\nu\,\partial_{xx} u_\theta$.

Si noti infine che il coefficiente $\lambda$ non è un numero puro. Il residuo
dell'equazione del calore si misura in $[u]/[t]$, mentre uno scarto sui dati si
misura in $[u]$; quindi $\lambda$ ha le dimensioni di $[t]^2$, e il suo valore
appropriato cambia con le unità di misura scelte. È una delle ragioni per cui
le PINN si addestrano di norma sull'equazione adimensionalizzata, con $u$, $x$
e $t$ riportati a scale caratteristiche di ordine uno.

`````

## Perché ci interessa

Il metodo è interessante per tre proprietà. La prima deriva dall'assenza di una
griglia; la seconda e la terza dal fatto che misure e legge fisica stanno nella
stessa loss. A queste si aggiunge un vantaggio di natura diversa, che viene
dalla rete stessa: alla fine dell'addestramento si ottiene una funzione
definita in ogni punto del **dominio**, cioè della regione in cui si cerca la
soluzione. A questa funzione si può chiedere il valore anche dove non è caduto
nessun punto di collocazione, e insieme al valore le derivate. Anche un
solutore classico, è vero, sa dare il valore fra due nodi della griglia,
ricostruendolo per interpolazione; ciò che la rete aggiunge sono le derivate
esatte, in ogni punto, della funzione che rappresenta (non della soluzione
vera, a cui la rete si avvicina soltanto).

La prima proprietà è che non c'è nessuna griglia da costruire. I punti di
collocazione si possono estrarre a caso anche dentro una forma complicata, come
il condotto di un'aorta, se si vuole sapere come vi scorre il sangue, o il
profilo di un'ala, se si vuole sapere come si comporta l'aria intorno. Un
solutore classico, prima di lavorare nel dominio, deve ricoprirlo con una
griglia fatta su misura per quella forma. Sa farlo, e ogni giorno ricopre aorte
e ali; costruire la griglia, però, è un lavoro lungo e da specialisti, che con
una PINN non serve. In questo caso il vantaggio della PINN è di comodità, non
di possibilità.

Quando le variabili indipendenti sono molte, invece, la griglia smette di
essere praticabile. Il caffè ha una sola variabile, il tempo, e i nodi della
griglia stanno allineati; la sbarra ne ha due, il tempo e la posizione lungo la
sbarra, e i nodi riempiono un rettangolo. Esistono problemi con dieci
variabili, nei quali i nodi vanno disposti in tutte le combinazioni: con dieci
nodi per variabile ne servono dieci su un segmento, cento su un quadrato, mille
su un cubo e $10^{10}$ con dieci variabili. Per questi problemi servono metodi
che non usano la griglia: la PINN è uno di questi metodi, e la media su cammini
casuali della {doc}`sezione sulle equazioni come
medie </PINN/equazioni-come-medie>` è un altro. Non è detto, tuttavia, che una
rete riesca davvero a risolverli: con molte variabili i risultati si ottengono
con varianti costruite appositamente, non con il metodo base, e la ricerca è
ancora in corso {cite}`hu2024tackling`.

La seconda proprietà riguarda i dati scarsi. Quando il laboratorio dispone
soltanto di tre sensori, la legge fisica colma i vuoti fra le misure: fra le
infinite curve che passano vicino ai tre punti misurati, la loss scarta quelle
che violano l'equazione nei punti di collocazione. Se il residuo si annullasse
in tutto il dominio, resterebbero soltanto le soluzioni dell'equazione, e fra
queste sceglierebbero le misure; con un numero finito di punti di collocazione
l'esclusione è soltanto approssimata, e la {doc}`sezione sulla legge dentro la
loss </PINN/come-funziona>` mostra fino a che punto.

La terza proprietà, la più sorprendente, riguarda i **problemi inversi**
(*inverse problems*).

`````{tab} Elementare

Il problema *diretto* è quello del caffè: conosci la regola e ricostruisci la
curva. Il problema *inverso* procede al contrario: hai osservato la curva, o
qualche suo punto, e vuoi scoprire una parte della regola che non conosci. Di
notte, ad esempio, la casa si raffredda: dalle temperature segnate ora per ora
si può capire quanto bene la casa trattiene il calore? Una domanda simile è
quella del medico legale che, dalla temperatura del corpo, vuole risalire
all'ora del decesso: conosce la regola e cerca la partenza. E dello stesso tipo
era la domanda di Le Verrier: dalle irregolarità nell'orbita di Urano si può
ricavare dove si trova il pianeta che non si vede? Anche i metodi classici
rispondono bene a queste domande, con procedure proprie e collaudate; per ogni
singola equazione, però, quelle procedure vanno riscritte da capo, e da
specialisti.

Per una PINN, invece, la parte di regola che manca (nell'esempio della casa,
quanto bene trattiene il calore) è semplicemente un numero in più, dello stesso
tipo dei pesi che la rete già regola: l'addestramento lo modifica finché fisica
e misure non si accordano. Questo funziona solo se le misure contengono
l'informazione cercata. Se quella notte fuori ci fosse stata la stessa
temperatura di dentro, la casa non si sarebbe raffreddata affatto e le letture
sarebbero tutte uguali: su quanto bene la casa trattiene il calore non
direbbero niente, né a una PINN né a nessun altro metodo.

`````

`````{tab} Superiore

Nel problema inverso un parametro dell'equazione, ad esempio la diffusività
$\alpha$, è incognito. Lo si promuove a variabile addestrabile e si minimizza
la stessa loss rispetto ai pesi della rete e al parametro,
$\hat{\theta},\hat{\alpha}=\arg\min_{\theta,\alpha}\mathcal{L}(\theta,\alpha)$.
Il residuo dipende ora anche da $\alpha$, e il gradiente della loss rispetto a
questo parametro si ottiene dalla stessa passata di backpropagation. La
soluzione e il parametro fisico si stimano così *insieme*, anche con misure
rumorose e incomplete. Serve però che il
parametro sia **identificabile** (*identifiable*) dai dati: se la soluzione
osservata è la stessa per più valori di $\alpha$, la loss ha un'intera famiglia
di minimi, e la discesa del gradiente si ferma nel punto in cui la porta
l'inizializzazione. Il caso limite è un profilo stazionario lineare, con
$\partial_t u = 0$ e $\partial_{xx} u = 0$: il residuo $\partial_t u -
\alpha\,\partial_{xx} u$ si annulla per ogni $\alpha$, e nessun metodo,
classico o neurale, può stimare il parametro.

Non bisogna però attribuire alla PINN un vantaggio che non ha: nemmeno i metodi
classici procedono per tentativi. Da mezzo secolo i problemi inversi vincolati
da una PDE dispongono di uno strumento, oggi maturo, il **metodo dello stato
aggiunto** (*adjoint method*), che ottiene il gradiente rispetto a tutti i
parametri incogniti con una risoluzione del problema diretto e una del problema
aggiunto {cite}`plessix2006adjoint`. Questo metodo va tuttavia scritto su
misura per ogni equazione, solutore diretto e aggiunto compresi, mentre la PINN
formula sempre lo stesso problema non vincolato in $(\theta, \alpha)$. La
{doc}`sezione su dove la fisica aiuta e dove no </PINN/applicazioni-limiti>`
riprende il confronto e vi aggiunge un concorrente ancora meno costoso. È
comunque questa naturalezza nel trattare i problemi inversi ad aver fatto la
fortuna delle PINN {cite}`raissi2019physics`. Il filone di ricerca che ne è
nato (reti vincolate dalla fisica, operatori neurali, scoperta di equazioni dai
dati) va oggi sotto il nome di **scientific machine learning**
{cite}`karniadakis2021physics`.

`````

## Un'onestà dovuta

[Le PINN non sostituiscono i solutori classici]{.pt-matita}, e il loro campo di
applicazione è più ristretto di quanto le tre proprietà lascino credere. Sono
utili quando legge e misure vanno usate insieme per rispondere alla stessa
domanda, quando le variabili in gioco sono troppe perché una griglia sia
praticabile, e nei problemi inversi. In quest'ultimo caso anche i metodi
classici sanno dare la risposta, ma richiedono un programma scritto su misura
per ogni equazione, mentre una PINN no. Sui problemi diretti, con geometria
regolare e senza dati da integrare, il confronto sistematico di Grossmann e
colleghi conclude che nel complesso le PINN non battono gli elementi finiti né
nel tempo necessario per ottenere la soluzione né nell'accuratezza
{cite}`grossmann2024can`.

`````{tab} Elementare

Su un problema ordinario (regola nota, forma regolare, nessuna misura da
combinare con la legge) il metodo a piccoli passi è nettamente migliore, perché
è più rapido e più preciso. Offre inoltre una garanzia che si conosce prima
ancora di cominciare il calcolo: si sa dimostrare che, accorciando i passi,
l'errore diminuisce, e si sa anche di quanto. Per i metodi più usati, dimezzare
i passi divide l'errore per quattro, o per sedici.

La garanzia vale a certe condizioni, che chi usa il metodo conosce in anticipo.
La più restrittiva, che riguarda i metodi più semplici, lega fra loro i due
passi della sbarra, quello lungo il ferro e quello nel tempo: se si dimezzano i
passi lungo il ferro, quelli nel tempo vanno divisi per quattro. Chi non
rispetta questa condizione vede un errore minuscolo crescere da solo. Se, ad
esempio, un punto della griglia ha un grado di troppo, al passo successivo ne
ha uno di meno, e i suoi due vicini uno di troppo; al passo dopo ancora ne ha
tre di troppo, e i vicini due di meno. L'errore cambia segno da un punto
all'altro e cresce a ogni passo, finché il calcolo restituisce temperature che
nessun termometro vedrà mai.

Se poi la storia da ricostruire presenta un salto netto invece di variare in
modo graduale, accorciare i passi serve molto meno: l'errore diminuisce ancora,
ma a ogni dimezzamento si riduce al massimo della metà.

Per una rete addestrata non si sa dimostrare niente di simile: l'addestramento
si ferma quando la rete smette di migliorare, e nessuno può garantire quanto
sia rimasta lontana dalla risposta giusta. Una PINN può impiegare minuti dove
il metodo classico impiega millisecondi, e a volte sbaglia senza che nulla lo
segnali.

`````

`````{tab} Superiore

Su un problema standard (equazione nota, geometria regolare, nessun dato da
integrare) le differenze finite e gli elementi finiti restano più veloci e più
accurati, e offrono garanzie di convergenza che un'ottimizzazione non convessa
non può dare. Per un metodo classico si dimostra un ordine di convergenza:
l'errore decresce come $O(h^p)$ al diminuire del passo $h$. La garanzia vale
soltanto sotto le ipotesi del teorema: lo schema deve essere consistente e
stabile (teorema di equivalenza di Lax, per problemi lineari ben posti), e la
soluzione esatta deve essere sufficientemente regolare, perché in presenza di
un urto l'ordine effettivo scende a uno o meno, qualunque sia $p$.

La condizione di stabilità ha spesso una forma esplicita. Lo schema esplicito
alle differenze centrate per l'equazione del calore, $u_i^{n+1} = u_i^n +
\rho\,(u_{i+1}^n - 2u_i^n + u_{i-1}^n)$ con $\rho = \alpha\,\Delta t/\Delta
x^2$, è stabile solo per $\rho \le 1/2$. Se si infittisce la griglia nello
spazio senza ridurre $\Delta t$ in proporzione a $\Delta x^2$, il parametro
$\rho$ supera la soglia, e il modo a scacchiera, che a ogni passo viene
moltiplicato per $1 - 4\rho < -1$, diverge.

Queste ipotesi si possono verificare in anticipo, mentre la discesa del
gradiente su una loss non convessa si può fermare in un minimo locale o in una
zona piatta, e non offre una garanzia paragonabile. Una PINN può richiedere
minuti di addestramento dove un solutore maturo impiega millisecondi, e a volte
fallisce senza preavviso {cite}`karniadakis2021physics`.

`````

## La legge dentro la loss, e i suoi limiti

La {doc}`sezione sulla legge dentro la loss </PINN/come-funziona>` costruisce
il metodo passo dopo passo, con una PINN scritta in PyTorch, e lo prova su una
molla che oscilla e si smorza. Presenta nell'ordine la rete, il residuo che
misura quanto la rete viola la regola, la loss che mette insieme i due
controlli e infine il problema inverso, con una parte della legge che fingeremo
di non conoscere. Per le equazioni di diffusione, la {doc}`sezione sulle
equazioni come medie </PINN/equazioni-come-medie>` propone un'altra lettura,
che evita la griglia calcolando la soluzione come media su cammini casuali.

Il capitolo si chiude con la {doc}`sezione su dove la fisica
aiuta </PINN/applicazioni-limiti>`, dedicata alle applicazioni (il sangue nelle
arterie, i materiali), alla mappa dei limiti (quando le PINN convengono e
quando no) e agli operatori neurali. Gli operatori neurali sono reti che
imparano il procedimento di soluzione, e non la soluzione di un singolo
problema. La stessa idea, con il procedimento appreso dai soli dati, sta alla
base dei modelli meteorologici neurali.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un’equazione differenziale non dice quanto vale una grandezza, ma come cambia
  (il caffè si raffredda tanto più in fretta quanto più è caldo rispetto alla
  stanza). Se si conoscono il punto di partenza e, quando conta anche lo
  spazio, che cosa succede ai bordi (le due estremità della sbarra che si
  scalda), tutta la storia è determinata. Questo vale per le regole semplici
  che si incontrano qui, quelle del caffè e della molla; per certe regole più
  difficili, come quelle dei fluidi, la questione è ancora aperta.
- I metodi classici suddividono il problema: ricoprono il dominio con una fitta
  rete di punti, la griglia, e avanzano da un punto all'altro. Sono accurati e
  velocissimi, e funzionano anche con forme complicate, ma la griglia va
  costruita su misura, e quando le grandezze in gioco sono molte il numero di
  punti cresce in modo esplosivo.
- Una PINN usa una rete neurale come curva candidata e la corregge con due
  esaminatori: il righello, che la tiene vicina alle (poche) misure e al punto
  di partenza, e il controllo della regola in punti scelti a caso, i punti di
  collocazione, dove ogni violazione fa salire la penalità
  {cite}`raissi2019physics`. Il metodo funziona perché una legge sa dire che
  una risposta è sbagliata anche quando nessuno sa dire quale sia quella
  giusta; fra un punto di collocazione e l'altro, però, la curva resta un po’
  libera. Lo stesso meccanismo con cui la rete si addestra, quello che a ogni
  passo le dice di quanto modificare ciascun peso, fornisce anche le pendenze
  necessarie per il controllo.
- Punti di forza: dati scarsi ma legge nota, molte grandezze in gioco, domini
  dalla forma complicata senza una griglia da costruire, e i problemi inversi,
  in cui la parte di regola che manca diventa un numero in più che
  l'addestramento regola, purché le misure ne conservino traccia.
- Limiti: sui problemi standard i metodi classici restano superiori, perché
  sono più rapidi e più precisi, e offrono una garanzia nota in anticipo; le
  PINN li affiancano, non li sostituiscono {cite}`karniadakis2021physics`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un’equazione differenziale non dice quanto vale una grandezza, ma come
  cambia; insieme alle condizioni iniziali e al contorno, questo basta a
  determinarla (ODE: una variabile indipendente; PDE: più di una). Per le ODE
  vale quando il secondo membro è lipschitziano, come in quelle del caffè e
  della molla, che si risolvono qui (Cauchy-Lipschitz); per le PDE si dimostra
  classe per classe, e per alcune, come Navier–Stokes in tre dimensioni,
  l'esistenza globale di soluzioni regolari è ancora un problema aperto.
- I solutori classici discretizzano il problema: differenze finite su griglie
  regolari, elementi e volumi finiti su maglie che seguono anche forme
  complicate. Sono accurati e veloci, con un ordine di convergenza $O(h^p)$
  dimostrato sotto ipotesi di consistenza, stabilità e regolarità, ma la
  griglia va costruita su misura, e con molte variabili i nodi sono $n^d$.
- Una PINN usa una rete $u_\theta(x,t)$ come soluzione candidata e la addestra
  con una loss composta da due parti: l'aderenza ai (pochi) dati, comprese le
  condizioni iniziali e al contorno, e una penalità sul residuo fisico
  $r_\theta = \partial_t u_\theta - \alpha\,\partial_{xx} u_\theta$ nei punti
  di collocazione {cite}`raissi2019physics`. Le derivate si calcolano con la
  differenziazione automatica, in modo esatto e senza griglia. Con punti
  estratti in modo uniforme, il termine di fisica è una stima Monte Carlo della
  media di $r_\theta^2$ sul dominio, per cui fra i punti di collocazione la
  rete resta libera.
- Punti di forza: dati scarsi ma leggi note, molte variabili, domini dalla
  forma complicata senza una griglia da costruire, e i problemi inversi, in cui
  il parametro incognito diventa una variabile addestrabile, purché sia
  identificabile dai dati.
- Limiti: sui problemi standard i solutori classici restano superiori, e le
  PINN ne sono un complemento, non un sostituto {cite}`karniadakis2021physics`.
```

`````
