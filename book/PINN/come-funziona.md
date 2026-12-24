---
titolo_ricerca: "PINN: scrivere la legge fisica nella funzione di perdita"
descrizione: "Come si costruisce una PINN: la penalità sulla legge, una molla
  come banco di prova, perché serve una curva liscia e come si risolve il
  problema inverso."
---
# La legge dentro la loss

A partire dalla {doc}`sezione sui tensori e su autograd </PyTorch/tensori>`, la
differenziazione automatica di PyTorch è servita quasi sempre a calcolare una
sola famiglia di derivate, quelle della loss rispetto ai pesi,
$\partial\mathcal{L}/\partial\theta$. Ciascuna risponde alla domanda *se
ritocco questo peso, quanto cambia l'errore?*, e per addestrare
classificatori, traduttori e generatori la stessa domanda è stata posta
milioni di volte.

Autograd, però, non distingue i pesi dalle altre grandezze: deriva qualunque
quantità del calcolo rispetto a qualunque tensore che vi compare, come la
stessa sezione sui tensori ha mostrato calcolando la derivata prima e la
seconda di $y = x^3$. Si può quindi porre una domanda diversa, e derivare anche
rispetto all'ingresso della rete, oltre che rispetto ai pesi.

Consideriamo una rete che riceve un istante di tempo $t$ e restituisce un
numero $u_\theta(t)$, ad esempio la posizione di un oggetto in quell'istante
($\theta$ indica l'insieme di tutti i pesi della rete). Disegnata su un foglio,
questa funzione è una curva. La derivata dell'uscita rispetto all'ingresso,
$u_\theta'(t)$, è la pendenza della curva, cioè la rapidità con cui la curva
sale o scende in quel punto. Derivando ancora si ottiene $u_\theta''(t)$, detta
per brevità **curvatura**, che misura quanto rapidamente cambia la pendenza,
cioè quanto la curva si piega (in geometria la curvatura dipende anche dalla
pendenza). Autograd calcola queste derivate in modo esatto, a meno degli errori
di arrotondamento della macchina, e non dividendo la differenza fra i valori in
due istanti vicini per il tempo che li separa, che è il modo in cui di solito
si stima una pendenza.

La rete diventa così una funzione di cui si conoscono, in ogni punto, il
valore, la pendenza e la curvatura. Queste tre grandezze bastano per chiederle
di rispettare un'equazione differenziale che contenga soltanto loro. Perché
la curvatura esista in ogni punto, però, la curva non deve avere spigoli (in
termini matematici, deve essere derivabile due volte). Questa proprietà
dipende dalla funzione di attivazione che la rete applica fra uno strato e
l'altro, che andrà quindi scelta con cura prima di scrivere il codice.

L'intero metodo delle PINN si basa sull'idea di calcolare le derivate rispetto
all'ingresso oltre che rispetto ai pesi. La tecnica di calcolo è quella di
sempre; è nuovo l'uso che se ne fa, cioè imporre alla rete un'equazione.

## Tre vincoli e una penalità

Per il moto di una molla, che ci farà da esempio, una PINN impone alla rete tre
vincoli, due sulla partenza della curva e uno sulla legge da rispettare in ogni
istante, e somma le loro violazioni in un'unica penalità da minimizzare.

`````{tab} Elementare

Uno studente riceve un compito insolito: disegnare su un foglio a quadretti la
curva di una molla che oscilla, cioè la linea che mostra, istante per istante,
di quanto il corpo appeso alla molla è spostato dalla posizione di riposo. Il
tempo scorre verso destra; la riga di mezzo è la posizione di riposo, e un
punto sopra quella riga vuol dire che il corpo è più in alto, uno sotto che è
più in basso. Non c'è nessuna tabella di valori da copiare, ma soltanto tre
vincoli:

1. la curva deve partire dal punto giusto, perché la molla è stata tirata
   fino a una certa altezza;
2. deve partire in piano, cioè con pendenza zero, perché il corpo è stato
   lasciato andare da fermo, e finché il corpo non si muove la curva non sale
   né scende;
3. in ogni punto del foglio deve rispettare la regola della molla: quanto la
   curva si piega in quel punto deve accordarsi con la sua altezza e con la
   rapidità con cui sale o scende. Le tre cose sono legate da una formula, che
   scriveremo fra poco con i numeri veri.

Il professore corregge in modo semplice e severo. Controlla la partenza, poi
punta il dito su una manciata di istanti e in ciascuno verifica la regola;
ogni violazione fa perdere punti. Quegli istanti li ha estratti a sorte una
volta sola, all'inizio, e da quel momento controlla sempre gli stessi. Lo
studente ritocca la curva e la riconsegna, più e più volte, finché i punti
persi non diventano pochissimi.

La cosa strana è che *nessuno dei due conosce la soluzione*: il professore
sa soltanto verificare la partenza e la regola. Eppure [lo studente può
arrivare alla curva giusta]{.pt-matita}, perché fra tutte le curve possibili
quella vera è l'unica che parte in quel modo *e* rispetta la regola
dappertutto. Una PINN è questo studente: la curva è la rete, i punti persi
sono la loss, e gli istanti su cui il professore punta il dito si chiamano
**punti di collocazione**.

Esiste però una scorciatoia: anche una riga piatta sulla posizione di riposo
rispetta la regola, perché un corpo fermo al centro resta fermo, e un foglio
con quella riga perde soltanto i punti della partenza. Per questo il
professore, come si usa con questi compiti, fa pesare la partenza cento volte
più della regola. Questo peso maggiore, però, non basta sempre a tenere lo
studente sulla strada giusta, perché può rispettare la partenza e poi, per
sistemare il resto del foglio, scivolare subito verso la riga piatta, perdendo
punti sulla regola soltanto nel breve tratto in cui la curva scende.

Quel «dappertutto» va tenuto a mente, perché è la parola decisiva. La curva
vera rispetta la regola in ogni singolo punto del foglio, mentre il professore
la controlla soltanto in una manciata di punti, e questa differenza avrà
conseguenze serie.

`````

`````{tab} Superiore

Sia $u_\theta : [0, T] \to \mathbb{R}$ una rete neurale con parametri
$\theta$, candidata a risolvere un'equazione differenziale che scriviamo in
forma compatta come $\mathcal{N}[u](t) = 0$, dove $\mathcal{N}$ è
l'operatore differenziale dell'equazione, con le condizioni iniziali
$u(0) = u_0$ e $u'(0) = v_0$. Il residuo della candidata è
$r_\theta(t) = \mathcal{N}[u_\theta](t)$, e si annulla in tutti e soli i
punti in cui la rete rispetta l'equazione. La loss da minimizzare è

$$
\mathcal{L}(\theta) =
\underbrace{\frac{1}{N_c} \sum_{j=1}^{N_c} r_\theta(t_j)^2}_{\text{fisica}}
\;+\;
\lambda_0 \underbrace{\Big[ \big(u_\theta(0) - u_0\big)^2
+ \big(u_\theta'(0) - v_0\big)^2 \Big]}_{\text{condizioni iniziali}},
$$

dove i $t_j$ sono gli $N_c$ **punti di collocazione** (*collocation
points*), cioè gli istanti del dominio, casuali o equispaziati, nei quali
esigiamo che l'equazione sia rispettata, e $\lambda_0 > 0$ bilancia i due
termini. Il peso si chiama $\lambda_0$, e non $\lambda$, perché è diverso dal
peso della loss vista in apertura di capitolo: là $\lambda$ moltiplicava il
termine di fisica, qui moltiplica le condizioni iniziali. Su quale termine
porre il peso è una convenzione; ciò che conta è il rapporto fra i due.

In generale, per una PDE su un dominio spaziale si aggiunge un termine della
stessa forma per le condizioni al contorno, calcolato su punti campionati sul
bordo. Se poi si dispone di misure $(t_i, u_i)$, si aggiunge anche il termine
dei dati $\frac{1}{N_d}\sum_{i=1}^{N_d} \big(u_\theta(t_i) - u_i\big)^2$,
come nella loss vista in apertura di capitolo.

Tutte le derivate che compaiono in $r_\theta$, nel nostro caso $u_\theta'$ e
$u_\theta''$, si ottengono con la differenziazione automatica rispetto
all'ingresso $t$, in modo esatto: senza rapporti incrementali e senza un
passo di discretizzazione.

Il solo termine di fisica ha un minimo banale: la funzione $u \equiv 0$
risolve l'equazione omogenea, e il suo residuo è nullo ovunque. Il termine
sulle condizioni iniziali serve quindi a selezionare la nostra soluzione
dentro la famiglia delle soluzioni dell'equazione, che per un'equazione
lineare del secondo ordine, come quella della molla che useremo come banco di
prova, è uno spazio a due dimensioni. Senza quel termine nulla distingue la
traiettoria che parte da $u(0)=1$ da quella che resta ferma a zero.

Anche con quel termine, però, il minimizzatore della loss non è unico in
senso stretto. Con $N_c$ punti di collocazione, cioè con un numero *finito*
di punti, infinite funzioni annullano il residuo in quei punti e rispettano le
due condizioni iniziali. La soluzione vera è l'unico minimo globale soltanto
se ci si restringe alle soluzioni dell'equazione, cioè nel limite in cui il
residuo è controllato su tutto il dominio e non solo sul campione. Fra un
punto di collocazione e il successivo dovrebbe essere la regolarità della rete
a tenerla vicina all'equazione; a rigore, però, la regolarità non le
impedisce affatto di oscillare. L'argomento della regolarità è asintotico:
vale quando i punti si infittiscono, e a $N_c$ finito garantisce molto meno
di quanto sembri. Ne seguono due conseguenze: i
punti devono essere abbastanza fitti rispetto alle scale della soluzione, e
una rete addestrata in questo modo può produrre un picco di residuo nel vuoto
fra due punti di collocazione, come accadrà nel paragrafo «Lo stesso codice, un
altro seme».

Per un'equazione lineare la grandezza che controlla l'errore si scrive in una
riga. Sia $e = u_\theta - u$ lo scarto dalla soluzione esatta della molla
sottosmorzata che useremo come banco di prova, $m u'' + c u' + k u = 0$.
Poiché $u$ risolve l'equazione omogenea, lo scarto risolve
$m e'' + c e' + k e = r_\theta$, con $e(0) = u_\theta(0) - u_0$ ed
$e'(0) = u_\theta'(0) - v_0$. Per variazione delle costanti si ottiene
$e(t) = e_h(t) + \int_0^t G(t - s)\, r_\theta(s)\,\mathrm{d}s$, dove $e_h$ è
la soluzione omogenea con i dati iniziali dello scarto e
$G(\tau) = e^{-\gamma\tau}\sin(\omega_d\tau)/(m\,\omega_d)$ è la funzione di
Green; $\gamma$ e $\omega_d$ sono il tasso di decadimento e la pulsazione
ricavati nel paragrafo «Una molla come banco di prova». Dato che
$|G| \le 1/(m\,\omega_d)$, si ha

$$
\max_{0 \le t \le T} |e(t)| \;\le\; |e(0)| + \frac{|e'(0)| + \gamma\,|e(0)|}{\omega_d}
\;+\; \frac{1}{m\,\omega_d}\int_0^T \big|r_\theta(s)\big|\,\mathrm{d}s .
$$

Ne segue che [l'errore è controllato dagli scarti iniziali e dall'integrale
del residuo su tutto l'intervallo]{.pt-matita}, e non dalla media di
$r_\theta^2$ sui punti di collocazione. Quell'integrale, a sua volta, per la
disuguaglianza di Cauchy-Schwarz non supera
$T\sqrt{\frac{1}{T}\int_0^T r_\theta^2}$, dove sotto la radice compare la
versione continua del termine di fisica. La loss stima questo integrale con
$N_c$ campioni, e un picco stretto che cade fra due di essi pesa
nell'integrale ma non nella loss. La differenza fra le due quantità è il
divario di generalizzazione della PINN.

Perché, allora, in pratica si sceglie $\lambda_0$ molto maggiore di 1? La
ragione che di solito se ne dà riguarda il raggiungimento del minimo, non la
sua selezione: i due termini non incidono allo stesso modo sulla discesa del
gradiente, e c'è il rischio che i pesi si muovano quasi soltanto nella
direzione dettata dalla fisica, trascurando l'unico ancoraggio disponibile.
Questo può accadere per due ragioni, che conviene tenere distinte perché non
agiscono sempre insieme.

La prima ragione è l’ampiezza dei gradienti. Il residuo si ottiene applicando
alla rete degli operatori differenziali, e i gradienti che tornano indietro da
quel ramo *possono* essere di ordini di grandezza più grandi di quelli del
termine sulle condizioni iniziali. Wang, Teng e Perdikaris documentano il
fenomeno su equazioni come quella di Helmholtz in due dimensioni, dove
l'hessiana del termine di fisica ha autovalori fino a $10^5$ e domina la
rigidezza del flusso del gradiente; per correggerlo usano pesi ristimati
durante l'addestramento {cite}`wang2021understanding`. Sull'oscillatore che ci
fa da banco di prova, però, il divario misurato è molto più modesto.
Consideriamo la rete all'inizializzazione, cioè nel momento in cui $\lambda_0$
va scelto, e calcoliamo due medie su tutti i pesi: quella di $|\partial
\mathcal{L}_{\text{fisica}} / \partial \theta|$ e quella del gradiente del
termine sulle condizioni iniziali, preso senza $\lambda_0$. Sui semi da 0 a 19
il rapporto fra le due medie ha mediana $2{,}4$, e in quattro semi su venti è
addirittura rovesciato. Per una ODE del secondo ordine con due scalari imposti
al tempo zero, parlare di «ordini di grandezza» sarebbe eccessivo.

La seconda ragione è quella che conta di più in questo problema, e riguarda la
direzione dei gradienti più che la loro ampiezza. Il residuo in un istante
lontano dalla partenza, poniamo $t_j = 8$, non contiene alcuna informazione
sulla partenza: lo annulla qualunque soluzione dell'equazione, compresa $u
\equiv 0$, e il gradiente che ne deriva spinge la rete verso la soluzione più
vicina, che all'inizializzazione è quasi sempre la curva piatta. L'informazione
contenuta in $u(0)=1$ dovrebbe invece propagarsi in avanti attraverso il
residuo, un tratto dopo l'altro, ma la discesa del gradiente non ha alcun
motivo di rispettare quest'ordine. Wang, Sankaran e Perdikaris chiamano il
fenomeno violazione della causalità, e lo correggono pesando il residuo di ogni
istante con $w_j = \exp\!\big(-\varepsilon \sum_{t_k < t_j}
r_\theta(t_k)^2\big)$. I pesi si calcolano a gradiente fermo, in PyTorch con
`.detach()`, perché se il gradiente li attraversasse la discesa potrebbe
spegnere il contributo di un istante facendo crescere i residui degli istanti
precedenti. Con questi pesi un istante conta solo quando quelli che lo
precedono sono già risolti {cite}`wang2024respecting`. Infittire i punti di
collocazione non sposta l'equilibrio fra il termine di fisica e quello sulla
partenza, perché il primo è una media, che non cresce con il numero dei punti,
e il secondo non ne dipende.

Nel primo caso il rimedio è aumentare il peso del termine debole; nel secondo è
cambiare l'ordine in cui la discesa soddisfa i vincoli, e un peso sulla sola
partenza non basta a imporlo. In entrambi i casi l'iperparametro ($\lambda_0$,
quando non lo si ristima durante l'addestramento, oppure la $\varepsilon$ dei
pesi causali) si sceglie a mano, per tentativi: è il primo dei limiti elencati
nella sezione su {doc}`dove la fisica aiuta e dove
no </PINN/applicazioni-limiti>`.

L'effetto del moltiplicatore, però, non è scontato: sull'oscillatore un peso
grande non è necessario per l'ancoraggio, perché con $\lambda_0 = 1$ la rete
rispetta ugualmente le condizioni iniziali, e non assicura nemmeno il percorso
giusto: sui dieci semi del confronto le corse che collassano sono cinque con
$\lambda_0 = 1$ e cinque con $\lambda_0 = 100$. Fra le corse riuscite, inoltre,
l'errore mediano è $7 \cdot 10^{-3}$ con 1 e $0{,}25$ con 100, come stampa il
confronto fra semi. Su questo problema un peso grande sulla partenza peggiora
la precisione senza ridurre i fallimenti: è una regola d'uso da verificare caso
per caso, non una garanzia.

`````

```{figure} ../figures/pinn-schema.svg
:name: fig-pinn-schema
:alt: "Schema del metodo PINN, da sinistra a destra. Le coordinate entrano in una rete neurale, che restituisce la curva candidata. Da lì partono due rami: in alto quello della fisica, dove si calcolano le pendenze della curva e si misura di quanto la curva viola la regola; in basso quello delle condizioni di partenza, di quelle sui bordi e delle eventuali misure. I due rami si sommano in un punteggio unico, dal quale una freccia tratteggiata torna indietro fino ai pesi della rete."
:width: 100%

L'anatomia di una PINN, da sinistra a destra: le coordinate entrano nella
rete, che risponde con la curva candidata; da lì partono due controlli, quello
della regola fisica (in alto) e quello delle condizioni di partenza, dei bordi
e delle eventuali misure (in basso); i due si sommano in un punteggio unico, e
la correzione torna indietro fino ai pesi della rete.
```

La {numref}`fig-pinn-schema` riassume il metodo. La rete $u_\theta$ riceve le
coordinate e restituisce la soluzione candidata, da cui partono due rami. Nel
ramo in alto autograd calcola le derivate della candidata rispetto
all'ingresso, e con queste si misura di quanto la candidata viola l'equazione.
Nel ramo in basso la candidata si confronta con le condizioni di partenza, con
quelle al bordo ($u = g$, dove $g$ è il valore che la soluzione deve assumere
sul bordo) e con le eventuali misure. I due contributi si sommano nella loss
$\mathcal{L}$, che si minimizza rispetto ai pesi $\theta$. Nella figura compare
un simbolo nuovo, la derivata parziale $\partial$, che serve quando la
grandezza dipende da più variabili. È il caso della sbarra di ferro
dell’{doc}`apertura del capitolo </PINN/overview>`: la sua temperatura cambia
sia lungo la sbarra sia nel tempo, e $\partial u / \partial t$ è la sua
variazione nel tempo a posizione fissata.

Lo scarto fra i due membri dell'equazione, che il ramo in alto calcola in ogni
punto, si chiama **residuo** (*residual*) e si indica con $r_\theta(t)$. Nel
racconto del compito in classe corrisponde alla misura di quanto la regola è
violata in quel punto, da cui dipendono i punti persi. La media dei suoi
quadrati sui punti di collocazione è il termine di fisica della loss,
$\mathcal{L}_{\text{fisica}}$ (`loss_fisica` nel codice). Elevare al quadrato
serve a due cose: a contare allo stesso modo una violazione verso l'alto e una
verso il basso, e a dare più peso alle violazioni grandi. Ne segue che la loss
di fisica cresce con il quadrato della violazione. Ad esempio, se il residuo
vale 3 in un punto e 1 in un altro, i due punti contribuiscono con 9 e con 1, e
una loss cento volte più alta corrisponde a violazioni in media (quadratica)
dieci volte più grandi.

La figura rappresenta il caso generale, quello di un'equazione con una
coordinata di spazio e una di tempo; la molla che useremo come banco di prova
è il caso più semplice, con il solo tempo in ingresso. In altri metodi le
derivate *rispetto all'ingresso* hanno un ruolo accessorio (il
{doc}`gradient penalty delle GAN </GAN/come-funziona>` deriva rispetto
all'ingresso del critico); nelle PINN sono il meccanismo centrale.

## Una molla come banco di prova

Serve un problema abbastanza semplice da avere una soluzione esatta, con cui
valutare la rete, e abbastanza ricco da non essere banale. Scegliamo il più
classico dei problemi di questo tipo, l’**oscillatore armonico smorzato**
(*damped harmonic oscillator*): un corpo appeso a una molla, con un po’
d'attrito che smorza gradualmente le oscillazioni. Per questo sistema la legge
di Newton è

$$
m\,u''(t) + c\,u'(t) + k\,u(t) = 0,
\qquad u(0) = 1, \quad u'(0) = 0,
$$

dove $u(t)$ è lo spostamento dalla posizione di riposo, $u'$ e $u''$ sono la
pendenza e la curvatura della curva, $m$ è la massa, $c$ il coefficiente di
smorzamento (l'attrito) e $k$ la rigidezza della molla. L'uguaglianza «$= 0$»
impone un'unica condizione: in ogni istante i tre termini, sommati, devono
dare zero. È questa la regola che la curva deve rispettare punto per punto. Le
condizioni $u(0)=1$ e $u'(0)=0$ dicono invece da dove si parte: al tempo zero
il corpo è spostato di 1 e viene lasciato andare da fermo. L'unità di misura
di questo 1 non è fissata, e non importa quale sia: possono essere
centimetri, metri o qualunque altra unità. Tutti gli scarti che seguono vanno
letti nella stessa unità, cioè come frazioni dello spostamento iniziale. Per
la molla scegliamo infine dei valori concreti: $m = 1$, $c = 0{,}4$, $k = 4$.

`````{tab} Elementare

Prima di leggere l'equazione conviene mettere in corrispondenza i due
vocabolari, quello della curva e quello del moto. La curva sul foglio *è* il
movimento del corpo appeso: la sua pendenza è la velocità, cioè quanto in
fretta il corpo si sposta, e la sua curvatura è l’accelerazione, cioè quanto
in fretta cambia quella velocità. Le stesse grandezze hanno due nomi diversi,
ed è per questo che una regola sul moto di un corpo si può far rispettare a
una linea tracciata su un foglio.

A questo punto l'equazione si legge come una regola di buon senso. Portiamo a
destra tutti i termini tranne il primo; la massa vale 1 e quindi non compare,
e resta: *accelerazione* $= -4 \times$ *posizione* $- 0{,}4 \times$
*velocità*. A destra ci sono due forze. La molla richiama sempre il corpo
verso il centro, tanto più forte quanto più è lontano (il fattore 4);
l'attrito lo frena sempre, tanto più quanto più va veloce (il fattore 0,4). I
due segni meno dicono che entrambe le forze agiscono all'indietro: la molla
contro lo spostamento, l'attrito contro il movimento. Ecco il calcolo a mano
nell'istante iniziale: la posizione è 1 e la velocità è 0, quindi
*accelerazione* $= -4 \cdot 1 - 0{,}4 \cdot 0 = -4$, e il corpo parte
richiamato con decisione verso il centro.

Chiunque abbia giocato con una molla sa che cosa succede: il corpo oscilla su e
giù, e ogni oscillazione è più bassa della precedente, perché l'attrito sottrae
energia a ogni passaggio. Con i nostri tre numeri un'oscillazione completa dura
3,16 secondi, e dopo 10 secondi l'ampiezza (l'altezza del rimbalzo, misurata
dalla posizione di riposo) è scesa al 13,5% di quella di partenza. L'attrito è
debole: se fosse dieci volte più forte i rimbalzi sparirebbero del tutto, e il
corpo tornerebbe al centro senza mai oltrepassarlo.

Nessuno dei due valori viene da un laboratorio: entrambi si ricavano dai tre
numeri della molla. La durata di un'oscillazione dipende dal rapporto fra la
rigidezza e la massa, e più precisamente dalla sua radice: una molla quattro
volte più dura oscilla due volte più in fretta. Il calo dell'ampiezza dipende
dall'attrito, e avviene sempre allo stesso ritmo: ogni secondo l'ampiezza perde
poco meno di un quinto del valore che ha, e così si dimezza ogni 3,47 secondi.
In dieci secondi i dimezzamenti sono quasi tre, e l'ampiezza passa da 1 a poco
più di un ottavo, cioè al 13,5%. Questa è la curva che lo studente del compito
in classe deve disegnare, e che la nostra rete dovrà imparare senza vederne
neppure un punto, tranne la partenza.

`````

`````{tab} Superiore

Si tratta di un'equazione lineare del secondo ordine a coefficienti costanti,
che si risolve con l'equazione caratteristica $m s^2 + c s + k = 0$, cioè
$s^2 + 0{,}4\,s + 4 = 0$. Per l'incognita usiamo la lettera $s$, e non $r$,
che in questo capitolo indica già il residuo. Il discriminante è negativo
($0{,}16 - 16 < 0$), quindi le radici sono complesse coniugate,
$s = -\gamma \pm i\,\omega_d$, con

$$
\gamma = \frac{c}{2m} = 0{,}2,
\qquad
\omega_d = \sqrt{\frac{k}{m} - \gamma^2}
= \sqrt{4 - 0{,}04} = \sqrt{3{,}96} \approx 1{,}98997,
$$

dove $\gamma$ è il tasso di decadimento e $\omega_d$ la **pulsazione
smorzata**, appena inferiore alla pulsazione naturale
$\omega_0 = \sqrt{k/m} = 2$. Il fattore di smorzamento vale
$\zeta = \gamma/\omega_0 = 0{,}1$, cioè lo smorzamento è debole. La soluzione
generale è $e^{-\gamma t}(A\cos\omega_d t + B\sin\omega_d t)$; imponendo
$u(0)=1$ si ottiene $A = 1$, e imponendo $u'(0)=0$ si ottiene
$B = \gamma/\omega_d \approx 0{,}1005$. La soluzione è quindi

$$
u(t) = e^{-0{,}2\,t}\left( \cos(\omega_d\,t)
+ \frac{0{,}2}{\omega_d}\,\sin(\omega_d\,t) \right),
\qquad \omega_d = \sqrt{3{,}96}.
$$

Verifichiamo le condizioni iniziali: $u(0) = 1 \cdot (1 + 0) = 1$ e, derivando,
$u'(0) = -\gamma \cdot 1 + \omega_d \cdot \gamma/\omega_d = -0{,}2 + 0{,}2 = 0$.
Entrambe sono soddisfatte. Il periodo vale
$2\pi/\omega_d \approx 3{,}16$, e l'inviluppo $e^{-\gamma t}$ si dimezza ogni
$\ln 2/\gamma \approx 3{,}47$ s, per cui vale $e^{-2} \approx 0{,}135$ per
$t = 10$: in poco più di tre oscillazioni l'ampiezza cala al 13,5% di quella
iniziale. Questa formula sarà il termine di confronto con cui valuteremo la
PINN.

`````

## La curva dev'essere liscia: perché tanh e non ReLU

Prima di scrivere la rete bisogna fare una scelta che finora è sempre stata
automatica. Una rete non è fatta solo di somme: fra uno strato e l'altro ogni
numero passa attraverso una funzione non lineare, la **funzione di
attivazione**, che stabilisce la forma delle curve che la rete sa disegnare. A
partire dalla {doc}`sezione sulle funzioni di attivazione
</RetiNeurali/funzioni-attivazione>` abbiamo usato quasi sempre la stessa, la
ReLU, che è la scelta giusta praticamente ovunque. Qui è esclusa in partenza,
per il motivo che mostra la {numref}`fig-curva-liscia-e-spezzata`.

```{figure} ../figures/curva-liscia-e-spezzata.svg
:name: fig-curva-liscia-e-spezzata
:alt: "Due colonne a confronto, con il tempo in ascissa e la stessa oscillazione smorzata di una molla. A sinistra, sotto il titolo «rete di sole ReLU», la curva è una spezzata di otto segmenti dritti incollati fra loro, e uno dei vertici è cerchiato; nel riquadro sotto, la curvatura è una riga piatta appoggiata sullo zero, interrotta da un cerchietto vuoto in corrispondenza di ogni vertice, dove non esiste. A destra, sotto il titolo «rete con tanh», la stessa oscillazione è una curva continua senza spigoli; nel riquadro sotto, la sua curvatura è a sua volta una curva continua che oscilla attorno allo zero e parte da meno quattro. La curvatura è il termine principale della regola della molla: a sinistra non c'è niente da misurare, a destra sì."
:width: 100%

Sopra, la stessa oscillazione disegnata da due reti diverse; sotto, la
curvatura di ciascuna. Una rete di sole ReLU sa solo incollare tratti dritti,
e un tratto dritto non si piega: la riga in basso a sinistra resta appoggiata
sullo zero, con un buco in ogni vertice. La tanh si piega dappertutto, e la sua
curvatura è a sua volta una curva.
```

`````{tab} Elementare

La curva deve essere liscia, e la ReLU non sa disegnare curve lisce. La ReLU
è fatta di due tratti dritti uniti in un angolo, e una rete di sole ReLU
produce curve dello stesso tipo: segmenti dritti attaccati uno dopo l'altro,
come una spezzata. Il motivo è che sommando tratti dritti si ottengono ancora
tratti dritti: con molti neuroni i tratti diventano moltissimi, ma restano
dritti.

[Una spezzata però non ha curvatura da nessuna parte]{.pt-matita}, perché un
tratto dritto non si piega, e negli angoli, dove si piegherebbe, la curvatura
non si riesce nemmeno a calcolare. E la curvatura è il termine principale
della regola della molla: con una curva a spezzata il professore
non vedrebbe più la parte più importante della regola, e darebbe voti alti a
curve che con la molla non hanno niente a che fare.

Serve allora una funzione che si pieghi dolcemente ovunque, senza angoli.
Quella che si usa ha la forma di una S sdraiata, centrata nello zero: a
sinistra è quasi piatta, sale ripida passando per il centro e torna quasi
piatta a destra, senza spigoli in nessun punto. Si chiama **tanh** e nel
programma si scrive `nn.Tanh()`. Nel resto del deep learning la ReLU ha preso
il suo posto; qui la tanh torna a essere la scelta giusta.

`````

`````{tab} Superiore

La ReLU è formata da due semirette, e una rete di sole ReLU calcola una
funzione *lineare a tratti*: la sua derivata prima è a gradini, e la derivata
seconda è nulla quasi ovunque. «Quasi» perché nei punti di raccordo fra un
tratto e l'altro la derivata seconda non esiste affatto; questi punti formano
però un insieme di misura nulla, e in pratica la derivata seconda si legge
come zero dappertutto. La sezione «Quante regioni taglia una rete» del
{doc}`capitolo sul deep learning </DeepLearning/overview>` conta quante siano
le regioni lineari e come crescano con la profondità.

Nel nostro residuo compare $u''$, che per una rete ReLU vale zero ovunque
autograd riesca a calcolarlo: il termine principale dell'equazione
diventerebbe invisibile alla loss. Il difetto, inoltre, è silenzioso:
chiedendo ad autograd la derivata seconda di una rete ReLU [non si ottiene un
errore né un `None`, si ottengono zeri]{.pt-matita}, e da quegli zeri nessun
peso riceve più alcun gradiente: il termine è presente, allunga il calcolo e
non modifica nulla. La `tanh`, al contrario, è liscia (derivabile infinite
volte, con derivate continue di ogni ordine), ed è infatti la scelta standard
delle PINN. Funzionano anche il seno e la softplus (una versione arrotondata
della ReLU), perché il requisito, in questo caso, è la regolarità. Non per
questo le tre funzioni sono intercambiabili: le attivazioni periodiche
cambiano le frequenze che la rete impara più rapidamente, un effetto che la
sezione sui limiti sfrutta come rimedio.

In generale la condizione dipende dall'ordine $p$ dell'equazione: il residuo
contiene derivate della rete fino all'ordine $p$, e perché il residuo sia
continuo l'attivazione deve avere altrettante derivate continue. Per addestrare
la rete la condizione non è sempre necessaria: con la ReLU, ad esempio,
un'equazione del primo ordine si può ancora addestrare, perché la derivata
della rete è costante a tratti e il residuo, pur discontinuo, ha un gradiente
rispetto ai pesi che non si annulla. Dal secondo ordine in poi la derivata
necessaria vale zero quasi ovunque, come nel caso della molla.

`````

## La PINN, riga per riga

Il codice è completo ed eseguibile, ed è diviso in tre parti: la
preparazione, il nucleo del metodo (le derivate rispetto all'ingresso) e
infine il confronto con la soluzione esatta.

```python
import numpy as np
import torch
from torch import nn

torch.manual_seed(42)

# Parametri fisici della molla: massa, smorzamento, rigidezza
m, c, k = 1.0, 0.4, 4.0

# La candidata soluzione: un MLP che da t produce u(t)
rete = nn.Sequential(
    nn.Linear(1, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 32), nn.Tanh(),
    nn.Linear(32, 1),
)

# Punti di collocazione: 200 istanti a caso in [0, 10]
t_c = 10.0 * torch.rand(200, 1)     # shape (200, 1)
t_c.requires_grad_(True)            # derivate RISPETTO ALL'INPUT

# L'istante iniziale, dove imporremo u(0)=1 e u'(0)=0
t_0 = torch.zeros(1, 1, requires_grad=True)

ottimizzatore = torch.optim.Adam(rete.parameters(), lr=1e-3)
```

La riga `t_c.requires_grad_(True)` chiede ad autograd di tracciare le
derivate rispetto all'ingresso, e non rispetto a un peso: è il cambio di
prospettiva da cui siamo partiti. La rete è molto piccola, un MLP con tre
strati nascosti da 32 unità e attivazione `tanh`, perché la funzione da
rappresentare è una curva liscia in una dimensione. I commenti `shape` danno
la forma dei tensori, in questo caso 200 righe per una colonna.

Il nucleo del metodo sono le due chiamate a `torch.autograd.grad` che calcolano
la derivata prima e la seconda (una terza dà la velocità di partenza), con due
argomenti che il ciclo di addestramento ordinario non usa. Uno dei due,
`create_graph`, è già comparso nella sezione sui tensori, per le derivate di
ordine superiore, e nel meta-apprendimento, per la stessa ragione: mantenere
derivabile la derivata appena calcolata. Il ciclo che contiene le due chiamate
ripete trentamila volte la stessa iterazione di correzione, e ciascuna
iterazione si chiama **epoca**:

```python
for epoca in range(30_000):
    ottimizzatore.zero_grad()

    # 1) fisica: residuo m*u'' + c*u' + k*u sui punti di collocazione
    u = rete(t_c)                                        # shape (200, 1)
    u_t = torch.autograd.grad(u, t_c, torch.ones_like(u),
                              create_graph=True)[0]      # u'(t)
    u_tt = torch.autograd.grad(u_t, t_c, torch.ones_like(u_t),
                               create_graph=True)[0]     # u''(t)
    residuo = m * u_tt + c * u_t + k * u
    loss_fisica = (residuo ** 2).mean()

    # 2) condizioni iniziali: u(0) = 1 e u'(0) = 0
    u_0 = rete(t_0)
    u_t0 = torch.autograd.grad(u_0, t_0, torch.ones_like(u_0),
                               create_graph=True)[0]
    loss_iniziale = (u_0 - 1.0).pow(2).mean() + u_t0.pow(2).mean()

    # 3) loss totale, con piu' peso all'unico ancoraggio che abbiamo
    loss = loss_fisica + 100.0 * loss_iniziale
    loss.backward()
    ottimizzatore.step()

    if epoca % 5_000 == 0:
        print(f"epoca {epoca:6d} | loss {loss.item():.2e}"
              f" | di cui fisica {loss_fisica.item():.2e}")
```

Il primo argomento nuovo è `torch.ones_like(u)`. Il tensore `u` è una colonna
di 200 valori, uno per ogni punto di collocazione, e il vettore di uni chiede
ad autograd le derivate di tutti e 200 in una sola chiamata[^vjp]. Poiché ogni
$u_j$ dipende soltanto dal suo $t_j$, le derivate non si mescolano: nella
colonna `u_t` la riga $j$ è $u_\theta'(t_j)$.

[^vjp]: Per la precisione, autograd calcola nativamente un
    prodotto vettore–jacobiana, $\mathbf{J}^\top \mathbf{v}$, dove
    $\mathbf{J}$ è la tabella di tutte le derivate di tutte le uscite rispetto
    a tutti gli ingressi (e la trasposta serve perché il risultato esce con la
    forma dell'ingresso, non con quella dell'uscita): qui $\mathbf{v}$ è il
    vettore di uni e $\mathbf{J}$ è diagonale, perché ogni uscita dipende da
    un solo ingresso, quindi il prodotto restituisce la colonna
    delle derivate.

Il secondo argomento è `create_graph=True`, senza il quale il metodo non
funzionerebbe: chiede ad autograd di *registrare anche il calcolo della
derivata*, in modo che la derivata resti a sua volta derivabile. La
registrazione serve per due ragioni. La prima è che bisogna derivare di nuovo:
`u_tt` è la derivata di `u_t`, quindi il grafo di calcolo di `u_t` deve
esistere. La seconda è più sottile: `u_t` e `u_tt` entrano *dentro la loss*, e
quando chiamiamo `loss.backward()` il gradiente deve poter attraversare anche
il calcolo delle derivate per arrivare fino ai pesi. Si tratta di derivare una
derivata, e per questo un'epoca di una PINN dura più di un'epoca di una
regressione ordinaria: oltre alla passata in avanti ce n'è una per la derivata
prima e una per la seconda, e la backward finale le attraversa tutte.

Resta da spiegare il $100$ che moltiplica `loss_iniziale`, cioè il
coefficiente $\lambda_0$ della loss. Il solo termine di fisica non ha una
risposta unica: lo soddisfa qualunque moto di *quella* molla, compresa una
curva piatta ferma sullo zero per sempre, perché un corpo fermo al centro,
senza nessuno che lo sposti, resta fermo, ed è esattamente ciò che la regola
dice. A distinguere la nostra traiettoria da tutte le altre ci sono soltanto
le due condizioni di partenza, e la prassi è assegnare loro un coefficiente
molto maggiore di uno, qui 100, perché la discesa non le trascuri. Il
confronto fra dieci semi del paragrafo «Lo stesso codice, un altro seme», che
ripete lo stesso addestramento con il coefficiente a 1, misura se su questo
problema il coefficiente serva davvero.

A guidare l'addestramento è Adam {cite}`kingma2015adam`, che usiamo come
scelta di partenza dalla {doc}`sezione su come far funzionare le reti
profonde </DeepLearning/ottimizzazione-regolarizzazione>` in poi. Dopo
trentamila epoche il risultato si confronta con la formula esatta della
molla, calcolata qui in NumPy:

```python
# La soluzione analitica, per dare i voti alla rete
gamma = c / (2 * m)                        # 0.2
omega_d = np.sqrt(k / m - gamma ** 2)      # sqrt(3.96) ~ 1.98997

t_test = np.linspace(0.0, 10.0, 500)
u_esatta = np.exp(-gamma * t_test) * (
    np.cos(omega_d * t_test) + (gamma / omega_d) * np.sin(omega_d * t_test)
)

def diagnosi(rete, t_controllo):
    """Tre misure che conviene tenere separate: la loss di fisica DOVE la
    rete e' stata controllata, la stessa media su una griglia fitta che non
    ha mai visto, e l'errore vero contro la formula esatta."""
    def loss_fisica_su(t):
        u = rete(t)
        u_t = torch.autograd.grad(u, t, torch.ones_like(u),
                                  create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t, torch.ones_like(u_t))[0]
        return ((m * u_tt + c * u_t + k * u) ** 2).mean().item()

    t_griglia = torch.tensor(t_test, dtype=torch.float32).reshape(-1, 1)
    t_griglia.requires_grad_(True)
    with torch.no_grad():
        errore = np.abs(rete(t_griglia).squeeze().numpy() - u_esatta)
    return loss_fisica_su(t_controllo), loss_fisica_su(t_griglia), errore


res_punti, res_griglia, errore = diagnosi(rete, t_c)
primi, ultimi = errore[t_test <= 5.0].max(), errore[t_test > 5.0].max()
print(f"loss di fisica sui 200 punti di collocazione: {res_punti:.2e}")
print(f"loss di fisica su una griglia fitta         : {res_griglia:.2e}")
print(f"errore massimo                              : {errore.max():.3f}")
print(f"  sui primi 5 secondi                       : {primi:.3f}")
print(f"  sugli ultimi 5 secondi                    : {ultimi:.3f}")

# La promessa si verifica sul posto.
assert errore.max() < 0.45, (
    f"errore massimo {errore.max():.3f}: la rete non sta ricostruendo "
    "l'oscillazione, e' collassata sulla curva piatta ferma sullo zero."
)
```

Eseguendo il programma, che su CPU richiede pochi minuti, si ottiene la
stampa seguente. Le ultime cifre dipendono dal processore su cui il programma
gira: trentamila passi di Adam amplificano le differenze di arrotondamento fra
due modi di sommare gli stessi numeri, quelle descritte nella sezione
{doc}`sull'analisi numerica </Matematica/analisi-numerica>`, e su un'altra
macchina può cambiare già la seconda cifra. Restano invece stabili gli ordini
di grandezza e i rapporti fra le righe, su cui si basa il ragionamento.

```text
epoca      0 | loss 1.03e+02 | di cui fisica 2.56e-01
epoca   5000 | loss 7.31e-02 | di cui fisica 7.30e-02
epoca  10000 | loss 4.80e-02 | di cui fisica 4.80e-02
epoca  15000 | loss 3.78e-02 | di cui fisica 3.22e-02
epoca  20000 | loss 3.91e-02 | di cui fisica 3.00e-02
epoca  25000 | loss 1.35e-02 | di cui fisica 1.35e-02
loss di fisica sui 200 punti di collocazione: 7.77e-03
loss di fisica su una griglia fitta         : 3.12e-02
errore massimo                              : 0.154
  sui primi 5 secondi                       : 0.070
  sugli ultimi 5 secondi                    : 0.154
```

Nelle stampe `7.77e-03` sta per $7{,}77 \cdot 10^{-3}$: il punto fa da
virgola, e la `e` è il «per dieci alla» già spiegato nella sezione {doc}`dal
notebook agli script </PyTorch/dal-notebook-agli-script>` a proposito di
`1e-3`. Le stampe periodiche si fermano a 25 000 perché arrivano ogni
cinquemila epoche e l'ultima cade lì; l'addestramento prosegue fino a 30 000,
e le cinque righe in fondo sono misurate alla fine.

La loss parte dall'ordine del centinaio e scende di circa quattro ordini di
grandezza, cioè si divide per diecimila. Quel centinaio, però, viene quasi
tutto dal termine sulla partenza: all'inizio la curva della rete parte da un
valore vicino a zero invece che da 1, e quell'errore, moltiplicato per 100,
costituisce la maggior parte del valore, mentre la fisica vale appena 0,26. A
cinquemila epoche la loss e la sua parte di fisica coincidono già: il termine
sulla partenza è diventato presto piccolissimo, e torna a pesare solo a tratti
(a ventimila epoche vale un quarto della loss). Da lì in poi la loss è dovuta
quasi tutta al termine di fisica, che in trentamila epoche si divide soltanto
per una trentina, da 0,26 a 0,0078.

Le cinque righe finali dicono due cose diverse.

La prima è che il metodo funziona. Della soluzione la rete ha visto soltanto la
partenza; il resto lo ha ricavato dalla legge, eppure nella prima metà del
tempo la sua curva oscilla con il periodo giusto e si smorza quasi con il ritmo
giusto. Nei primi cinque secondi lo scarto dalla formula esatta arriva al
massimo a circa sette centesimi dell'ampiezza iniziale, un risultato notevole
per una curva ricostruita da una regola e da due numeri.

La seconda è che [quella curva non è accurata quanto la loss di fisica
lascerebbe credere]{.pt-matita}. Sui 200 punti in cui la regola è stata
controllata la loss di fisica vale $8 \cdot 10^{-3}$, quindi la legge della
molla risulta rispettata quasi alla lettera; lo scarto massimo dalla
soluzione vera, però, è $0{,}15$, cioè il 15% dello spostamento di partenza,
e le due curve sovrapposte si distinguono benissimo.

Quel 15% va giudicato con più severità, perché lo scarto non è distribuito in
modo uniforme: nei primi cinque secondi arriva al massimo a circa 0,07, negli
ultimi a 0,15, e lì la rete comincia ad appiattirsi mentre la molla vera sta
ancora oscillando. Nella parte finale l'oscillazione vera si è ormai ridotta
parecchio, e al decimo secondo è scesa al 13,5% dello spostamento di partenza.
Uno scarto di 0,15, in un tratto in cui la molla vera si muove ormai così poco,
indica che lì la rete ha di fatto smesso di seguire l'oscillazione.

La loss di fisica sulla griglia fitta aggiunge un'altra informazione: sugli
istanti che la rete non ha mai visto vale $3 \cdot 10^{-2}$, quattro volte
più che nei punti controllati. La rete, cioè, rispetta la legge un po’ meglio
dove viene controllata che dove non lo è. In questo caso la differenza è
modesta, ma vedremo fra poco quanto può crescere.

```{figure} ../figures/pinn-residuo.svg
:name: fig-pinn-residuo
:alt: "Due pannelli sovrapposti, con il tempo in ascissa. In alto la curva della rete, che nel corso dell'addestramento passa da quasi piatta a sovrapposta all'oscillazione smorzata della soluzione esatta, con lo scarto massimo che cala da 1,009 a 0,154. In basso le barre del residuo in sedici dei duecento punti di collocazione: all'inizio crescono da sinistra a destra e dalla metà in poi superano il tratteggio orizzontale che segna il residuo medio alla partenza; alla fine sono briciole, e la media dei quadrati è passata da 2,6 per dieci alla meno uno a 7,8 per dieci alla meno tre."
:width: 100%

Lo stesso addestramento guardato dai due lati che contano: mentre la curva
della rete si accosta alla soluzione esatta (in alto), il residuo nei punti di
collocazione si abbassa fino a diventare una briciola (in basso). Le
istantanee sono epoche vere dello stesso addestramento, con il seme 42.
```

La {numref}`fig-pinn-residuo` mostra le due misure una sopra l'altra,
dall'inizializzazione fino alla trentamillesima epoca. Il numero in basso a
destra è il termine di fisica, che come si è visto si riduce di una trentina
di volte: parte
da $2{,}6 \cdot 10^{-1}$, ventisei centesimi, e arriva a
$7{,}8 \cdot 10^{-3}$, poco meno di otto millesimi. Il pannello superiore
mostra invece dove resta lo scarto: le due curve sono sovrapposte per metà
dell'intervallo e si separano nella parte finale.

Con un altro seme il contrasto fra i due numeri, una loss di fisica piccola e
un errore grande, diventa molto più netto.

## Lo stesso codice, un altro seme

Nel programma c'è una riga che non abbiamo ancora commentato,
`torch.manual_seed(42)`, all'inizio. Una rete comincia sempre con i pesi
estratti a caso, perché se partissero tutti uguali i neuroni resterebbero
uguali per sempre. L'estrazione dipende da un numero iniziale che si chiama
**seme** (*seed*): con lo stesso seme si ottiene la stessa estrazione, e
quindi lo stesso risultato. Di solito fissare il seme serve al lettore, che
così, ripetendo l'esperimento, ritrova i nostri numeri, salvo le cifre che
cambiano da un processore all'altro. Qui conta molto di più, perché cambiando
quel 42 cambia la conclusione.

Abbiamo scelto apposta il seme 7 fra quelli con cui la corsa fallisce, per
osservare da vicino il fallimento; per corsa intendiamo l'intero
addestramento, dall'inizializzazione all'ultima epoca. Il confronto su dieci
semi dice quanto spesso succeda, e il risultato da ricordare è la frazione di
corse che falliscono: su
un'altra macchina, dove le cifre dell'addestramento cambiano, a fallire
potrebbe essere un altro seme, ma quella frazione resta.

Raccogliamo l'addestramento di prima in una funzione, così da poterlo
ripetere cambiando soltanto il seme. Il codice è lo stesso riga per riga, con
in più la stampa periodica delle due misure che ci interessano.

```python
def addestra(seme, epoche=30_000, peso=100.0, verboso=True):
    """Come l'addestramento di sopra: cambia solo il punto di partenza
    (e, se lo si chiede, il moltiplicatore delle condizioni iniziali)."""
    torch.manual_seed(seme)
    rete = nn.Sequential(
        nn.Linear(1, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 1),
    )
    t_c = 10.0 * torch.rand(200, 1)
    t_c.requires_grad_(True)
    t_0 = torch.zeros(1, 1, requires_grad=True)
    ottimizzatore = torch.optim.Adam(rete.parameters(), lr=1e-3)

    for epoca in range(epoche):
        ottimizzatore.zero_grad()
        u = rete(t_c)
        u_t = torch.autograd.grad(u, t_c, torch.ones_like(u),
                                  create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t_c, torch.ones_like(u_t),
                                   create_graph=True)[0]
        loss_fisica = ((m * u_tt + c * u_t + k * u) ** 2).mean()

        u_0 = rete(t_0)
        u_t0 = torch.autograd.grad(u_0, t_0, torch.ones_like(u_0),
                                   create_graph=True)[0]
        loss_iniziale = (u_0 - 1.0).pow(2).mean() + u_t0.pow(2).mean()

        (loss_fisica + peso * loss_iniziale).backward()
        ottimizzatore.step()

        # loss di fisica ed errore vero, fianco a fianco
        if verboso and epoca % 2_500 == 0:
            errore_ora = diagnosi(rete, t_c)[2].max()
            print(f"epoca {epoca:6d} | loss di fisica {loss_fisica.item():.2e}"
                  f" | errore vero {errore_ora:.3f}")

    return rete, t_c


rete_7, t_c7 = addestra(seme=7)
res_punti_7, res_griglia_7, errore_7 = diagnosi(rete_7, t_c7)

print(f"\n{'':<24}{'seme 42':>10}{'seme 7':>12}")
print(f"{'loss fisica, suoi punti':<24}{res_punti:>10.2e}{res_punti_7:>12.2e}")
print(f"{'loss fisica, griglia':<24}{res_griglia:>10.2e}{res_griglia_7:>12.2e}")
print(f"{'errore vero':<24}{errore.max():>10.3f}{errore_7.max():>12.3f}")

# Dentro la corsa del seme 7, su una griglia di ventimila istanti
t_f = torch.linspace(0.0, 10.0, 20_001).reshape(-1, 1).requires_grad_(True)
u_f = rete_7(t_f)
u_f_t = torch.autograd.grad(u_f, t_f, torch.ones_like(u_f),
                            create_graph=True)[0]
u_f_tt = torch.autograd.grad(u_f_t, t_f, torch.ones_like(u_f_t))[0]
r_f = (m * u_f_tt + c * u_f_t + k * u_f).detach().numpy().ravel()
u_f, t_f = u_f.detach().numpy().ravel(), t_f.detach().numpy().ravel()
picco = np.abs(r_f).argmax()
punti = np.sort(t_c7.detach().numpy().ravel())
prima, dopo = punti[punti < t_f[picco]].max(), punti[punti > t_f[picco]].min()
buco = (t_f >= prima) & (t_f <= dopo)
sopra = np.abs(r_f) > np.abs(r_f[picco]) / 2      # il picco a meta' altezza
sx = dx = picco
while sopra[sx - 1]:
    sx -= 1
while sopra[dx + 1]:
    dx += 1
largo = t_f[dx] - t_f[sx]
print(f"\nseme 7: u(0) = {u_f[0]:.4f}, e per t > 2 resta entro "
      f"{np.abs(u_f[t_f > 2]).max():.3f} dallo zero")
print(f"residuo massimo in valore assoluto {np.abs(r_f[picco]):.0f}, "
      f"a t = {t_f[picco]:.3f}, largo {largo:.2f} a metà altezza")
print(f"fra i punti di collocazione {prima:.3f} e {dopo:.3f} la curva "
      f"scende a {u_f[buco].min():.3f}")
print(f"e risale a {u_f[buco][-1]:.3f}")

# Le tre affermazioni che i numeri qui sopra devono reggere:
assert res_punti_7 < res_punti, (
    "il seme 7 non ha piu' la loss di fisica piu' bassa dei due."
)
assert errore_7.max() > errore.max(), (
    "il seme 7 non collassa piu' su questa versione di PyTorch."
)
assert res_griglia_7 > res_griglia, (
    "la loss di fisica fuori dai punti di collocazione non e' piu' alta."
)
```

La corsa con il seme 7 stampa i valori seguenti. La colonna «errore vero»
riporta la distanza massima fra la curva della rete e la formula esatta,
sempre in frazioni dello spostamento di partenza, che vale 1: un valore di
0,879 vuol dire che in qualche istante la rete sbaglia di quasi tutto lo
spostamento da cui il corpo era partito.

| epoca | loss di fisica | errore vero |
|---:|---:|---:|
| 0 | $1{,}44 \cdot 10^{-1}$ | 0,879 |
| 2 500 | $6{,}10 \cdot 10^{-2}$ | 0,497 |
| 5 000 | $5{,}62 \cdot 10^{-2}$ | 0,467 |
| 7 500 | $5{,}41 \cdot 10^{-2}$ | 0,453 |
| 10 000 | $5{,}22 \cdot 10^{-2}$ | 0,444 |
| 12 500 | $4{,}74 \cdot 10^{-2}$ | 0,440 |
| 15 000 | $3{,}67 \cdot 10^{-2}$ | 0,431 |
| 17 500 | $3{,}35 \cdot 10^{-2}$ | 0,432 |
| 20 000 | $8{,}57 \cdot 10^{-3}$ | 0,499 |
| 22 500 | $3{,}24 \cdot 10^{-4}$ | 0,709 |
| 25 000 | $9{,}03 \cdot 10^{-5}$ | 0,720 |
| 27 500 | $5{,}46 \cdot 10^{-5}$ | 0,723 |

Il nodo della questione sta nella seconda metà della tabella. Fra le 17 500 e
le 27 500 epoche la loss di fisica si divide per seicento, da $3{,}35 \cdot
10^{-2}$ a $5{,}46 \cdot 10^{-5}$, e chi guardasse soltanto la loss direbbe che
lì l'addestramento è migliorato decisamente. Nello stesso tratto l'errore vero
peggiora, da 0,43 a 0,72, cioè da meno di mezzo spostamento di partenza a quasi
tre quarti. Le due colonne, che dovrebbero indicare la stessa tendenza, vanno
in direzioni opposte.

Alla fine il programma confronta le due corse e misura la curva del seme 7 su
una griglia fitta di ventimila istanti:

```text
                           seme 42      seme 7
loss fisica, suoi punti   7.77e-03    4.77e-04
loss fisica, griglia      3.12e-02    1.23e+03
errore vero                  0.154       0.720

seme 7: u(0) = 0.9993, e per t > 2 resta entro 0.012 dallo zero
residuo massimo in valore assoluto 659, a t = 1.263, largo 0.02 a metà altezza
fra i punti di collocazione 1.205 e 1.415 la curva scende a -0.565
e risale a -0.007
```

Le ultime righe dicono che cosa è successo. La curva rispetta in pieno la
partenza ($u_\theta(0) = 0{,}9993$); poi scende, e scendendo va una sola volta
sotto lo zero; da lì in avanti si appiattisce e non si muove più. Dal secondo 2
in poi, per tutti gli otto secondi che restano, sta a meno di $0{,}012$ dallo
zero, mentre la molla vera in quel tratto compie ancora due oscillazioni e
mezza.

La curva attraversa lo zero una volta sola, contro le sei volte della soluzione
vera, che lo attraversa a ogni mezza oscillazione (gli attraversamenti si
contano nella colonna «zeri» della tabella delle sei corse). Contarli è un modo
rapido di vedere se una curva sta ancora oscillando, purché si guardi anche
l'ampiezza: una curva che si limita a incresparsi attorno allo zero lo
attraversa sei volte senza oscillare affatto. La nostra curva si è arresa alla
riga dritta sullo zero, quella che rispetta la regola senza dire niente, e che
prende il nome di **soluzione banale** (*trivial solution*).

Il confronto fra le due corse dice anche di più, e spiega perché la loss di
fisica si misura in due posti invece che in uno. Sui duecento istanti in cui è
stata controllata, la rete del seme 7 ha una loss di fisica più di dieci volte
più bassa di quella del seme 42; sulla griglia fitta di istanti che non ha mai
visto, la sua loss è decine di migliaia di volte più alta. Fra le due loss
della stessa rete, quella misurata dove è stata controllata e quella misurata
altrove, c'è un fattore di milioni: la stessa rete, nello stesso momento,
riceve due giudizi opposti. (Sono rapporti fra medie di quadrati, e per
risalire a quanto la regola è violata bisogna prendere la radice: un fattore di
milioni fra le loss corrisponde a un fattore di oltre mille fra le violazioni,
che resta enorme.)[^risale]

[^risale]: A 27 500 epoche la loss di fisica del seme 7 era
    $5{,}5 \cdot 10^{-5}$, alla fine è $4{,}8 \cdot 10^{-4}$: una discesa del
    gradiente non scende sempre, e nelle ultime duemilacinquecento epoche quel
    termine è risalito. Di quanto, dipende dalla macchina su cui si addestra,
    perché è una cifra che cambia da un processore all'altro; la sostanza
    non cambia.

Una loss di fisica bassa, quindi, non garantisce la soluzione giusta anche
per un'altra ragione: è stata ottenuta soltanto nei punti in cui la rete viene
controllata, e fuori da quei punti la rete può violare la regola di molto.

`````{tab} Elementare

È la scorciatoia di cui parlavamo all'inizio, quella che il peso cento sulla
partenza doveva rendere poco conveniente. Uno studente che consegna un foglio
con una riga dritta sullo zero non viola la regola della molla, perché un
corpo fermo al centro resta fermo. Il professore, che non conosce la
soluzione e sa soltanto verificare la regola, non ha nulla da obiettare.
L'unica cosa che distingue quel foglio da quello giusto è la partenza, e lo
studente, come si è visto, la rispetta comunque: è il resto del foglio a
scivolare verso la riga piatta.

C'è poi una seconda scorciatoia, che spiega perché i due punteggi sono così
diversi. Ricordi il «dappertutto» che avevamo chiesto di tenere a mente? Il
professore non controlla dappertutto, ma soltanto duecento istanti, sempre
gli stessi, e lo studente ha finito per rispettare la regola *solo lì*.

Guardiamo ora che cosa fa la curva fra un controllo e l'altro. Due punti di
controllo cadono a 1,205 e a 1,415 secondi: fra loro passano due decimi di
secondo, quattro volte la distanza media fra un punto del campione e il
successivo, che con duecento punti su dieci secondi è un ventesimo di secondo.
Quei punti sono stati estratti a sorte, e il caso li ha lasciati radi in quel
tratto.

La curva arriva in quel tratto scendendo, tocca il fondo a $-0{,}57$ e in quei
due decimi di secondo risale di colpo fino a sfiorare lo zero, dove resta per
tutto il tempo rimanente. È questo lo strappo con cui la curva smette di
oscillare, e avviene tutto fra un controllo e l'altro. Proprio perché
lo strappo è così stretto, lì la curva si piega moltissimo, e la regola della
molla riguarda soprattutto quanto la curva si piega. Se il professore
puntasse il dito lì, il compito verrebbe bocciato.

Il professore, però, lì non punta il dito. Sul suo registro il compito è
quasi perfetto, mentre il disegno è sbagliato due volte: è piatto dove
dovrebbe oscillare, e per diventare piatto ha fatto uno strappo dove nessuno
controlla. Non c'è furbizia da parte di nessuno: l'unico modo che lo studente
ha di prendere buoni voti è rispettare la regola dove viene controllato, e
nel punteggio non c'è nulla che gli chieda di rispettarla anche altrove.

`````

`````{tab} Superiore

Nel fallimento di questa corsa si sommano due meccanismi distinti.

Il primo è la degenerazione del termine di fisica, già osservata quando
abbiamo scritto la loss: poiché $u \equiv 0$ risolve l'equazione omogenea, il
minimo della sola loss di fisica è degenere e comprende la soluzione banale.
Il termine sulle condizioni iniziali dovrebbe selezionare la nostra soluzione
fra le infinite possibili, ma agisce su un singolo istante, e
$\lambda_0 = 100$ rende la scorciatoia meno attraente senza vietarla. La rete
infatti rispetta la partenza, $u_\theta(0) = 0{,}9993$, e mantiene il residuo
quasi nullo nei punti in cui viene interrogata. È la violazione della
causalità descritta a proposito del peso sulla partenza, che la sezione sui
limiti chiama mancanza di ordine causale: la loss somma residui su punti
sparsi nel dominio, e nulla obbliga la rete a propagare in avanti nel tempo
l'informazione della partenza.

Il secondo è il campionamento finito, che conferma direttamente l'avvertenza
fatta a proposito dell'unicità del minimizzatore: fra un punto di collocazione
e il successivo la regolarità della rete non le impedisce affatto di oscillare.
In questo caso è successo davvero, e si vede nel residuo: su una griglia di 20
000 istanti il residuo puntuale $|r_\theta|$ raggiunge un massimo di $6{,}6
\cdot 10^2$ a $t = 1{,}263$, con un picco largo $0{,}02$ secondi a metà
altezza. I due punti di collocazione fra cui cade il picco stanno a $1{,}205$ e
a $1{,}415$, a $0{,}21$ secondi l'uno dall'altro, cioè a quattro volte la
distanza media fra due punti consecutivi del campione. Il picco cade quindi nel
vuoto fra quei due punti, e ne occupa un decimo.

Il picco ha anche un effetto visibile sulla soluzione: dentro lo stesso
intervallo $u_\theta$ tocca il fondo a $-0{,}565$ e risale a $-0{,}007$, un
salto di $0{,}56$ compiuto interamente fra due istanti in cui la rete non viene
interrogata. È lì che la rete abbandona la discesa e passa alla curva piatta
che manterrà fino alla fine: per $t > 2$ resta entro $1{,}2 \cdot 10^{-2}$
dallo zero. Questa è la situazione descritta dalla stima con la funzione di
Green: il picco pesa interamente nell'integrale di $|r_\theta|$, che controlla
l'errore, e per niente nella media sui punti di collocazione, che è la quantità
minimizzata. Una rete `tanh` con tre strati da 32 neuroni ha abbastanza
capacità per produrre un picco stretto dove non viene interrogata, e duecento
punti su dieci secondi non bastano a impedirglielo. La regolarità della rete è
un argomento asintotico, non una garanzia a $N_c$ finito: assicura che, se le
derivate della rete restano limitate, il divario si chiude infittendo i punti,
non che sia già chiuso.

`````

Il seme 7 non è l'unico a fallire. Ripetiamo lo stesso programma su altri
quattro semi, 0, 1, 2 e 3, e ordiniamo le sei corse, comprese quelle con i semi
42 e 7, dalla loss di fisica sui duecento punti più bassa alla più alta. Sei
corse, di cui due scelte da noi, non sono però un campione: per averne uno, lo
stesso programma porta i semi a dieci (da 0 a 8, più il 42) e li addestra due
volte, con il coefficiente $\lambda_0$ delle condizioni iniziali a 100 e a 1.
In entrambi i casi conta le corse che collassano, cioè quelle con un errore
maggiore di 0,45, la soglia che il primo addestramento usava per dichiarare una
corsa collassata. Infine misura, sui semi da 0 a 19, il rapporto fra i
gradienti dei due termini all'avvio. In tutto sono diciotto addestramenti in
più, una ventina di minuti su CPU.

```{code-block} python
:class: pt-lento

def attraversamenti(rete):
    """Quante volte la curva della rete passa per lo zero in dieci secondi."""
    t = torch.tensor(t_test, dtype=torch.float32).reshape(-1, 1)
    with torch.no_grad():
        u = rete(t).squeeze().numpy()
    return int((np.sign(u[1:]) != np.sign(u[:-1])).sum())

risultati = {42: (rete, t_c), 7: (rete_7, t_c7)}
for seme in (0, 1, 2, 3):
    risultati[seme] = addestra(seme, verboso=False)

righe = []
for seme, (r, tc) in risultati.items():
    res, _, err = diagnosi(r, tc)
    righe.append((res, seme, err.max(), attraversamenti(r)))
print("seme   loss fisica   errore   zeri")
for res, seme, err, zeri in sorted(righe):
    print(f"{seme:4d}   {res:11.1e}    {err:.3f}   {zeri:4d}")

# il moltiplicatore a 1, sullo stesso seme 42
rete_1, t_c1 = addestra(seme=42, peso=1.0, verboso=False)
res_punti_1, res_griglia_1, errore_1 = diagnosi(rete_1, t_c1)
with torch.no_grad():
    u0_1 = rete_1(torch.zeros(1, 1)).item()
print(f"\npeso 1: loss di fisica sui punti {res_punti_1:.2e}, "
      f"sulla griglia {res_griglia_1:.2e}")
print(f"        errore vero {errore_1.max():.3f}, u(0) = {u0_1:.4f}")

# i due moltiplicatori, 1 e 100, sugli stessi dieci semi
semi = (0, 1, 2, 3, 4, 5, 6, 7, 8, 42)
for seme in (4, 5, 6, 8):
    risultati[seme] = addestra(seme, verboso=False)
con_peso_1 = {42: (rete_1, t_c1)}
for seme in semi[:-1]:
    con_peso_1[seme] = addestra(seme, peso=1.0, verboso=False)
print()
for peso, corse in ((1, con_peso_1), (100, risultati)):
    err = np.array([diagnosi(*corse[s])[2].max() for s in semi])
    riuscite, n_coll = err[err <= 0.45], (err > 0.45).sum()
    # intervallo di Wilson al 95% per la frazione di corse che collassano
    q, z = n_coll / 10, 1.96
    centro = (q + z**2 / 20) / (1 + z**2 / 10)
    mezzo = z * np.sqrt(q * (1 - q) / 10 + z**2 / 400) / (1 + z**2 / 10)
    print(f"peso {peso:3d}: collassano {n_coll} corse su 10 "
          f"(al 95%, fra {centro - mezzo:.0%} e {centro + mezzo:.0%})")
    print(f"          riuscite: la migliore sbaglia di {riuscite.min():.3f}, "
          f"la mediana di {np.median(riuscite):.3f}")

def rapporto_gradienti(seme):
    """Ampiezza media dei gradienti della fisica contro quelli delle
    condizioni iniziali, sulla rete appena inizializzata."""
    torch.manual_seed(seme)
    r = nn.Sequential(
        nn.Linear(1, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 1),
    )
    tc = 10.0 * torch.rand(200, 1)
    tc.requires_grad_(True)
    t0 = torch.zeros(1, 1, requires_grad=True)
    u = r(tc)
    u_t = torch.autograd.grad(u, tc, torch.ones_like(u), create_graph=True)[0]
    u_tt = torch.autograd.grad(u_t, tc, torch.ones_like(u_t),
                               create_graph=True)[0]
    fisica = ((m * u_tt + c * u_t + k * u) ** 2).mean()
    u0 = r(t0)
    u_t0 = torch.autograd.grad(u0, t0, torch.ones_like(u0),
                               create_graph=True)[0]
    iniziale = (u0 - 1.0).pow(2).mean() + u_t0.pow(2).mean()
    pesi = list(r.parameters())
    g_f = torch.autograd.grad(fisica, pesi, retain_graph=True)
    g_i = torch.autograd.grad(iniziale, pesi)
    media = lambda gs: torch.cat([g.abs().flatten() for g in gs]).mean()
    return (media(g_f) / media(g_i)).item()

rapporti = np.array([rapporto_gradienti(s) for s in range(20)])
print(f"\nrapporto fra i gradienti all'avvio: "
      f"mediana {np.median(rapporti):.1f}, "
      f"rovesciato in {(rapporti < 1).sum()} semi su 20")
```

```text
seme   loss fisica   errore   zeri
   7       4.8e-04    0.720      1
   3       1.7e-03    0.629      4
  42       7.8e-03    0.154      6
   1       1.7e-02    0.212      5
   0       2.7e-02    0.259      5
   2       3.1e-02    0.289      5

peso 1: loss di fisica sui punti 1.94e-05, sulla griglia 2.78e+00
        errore vero 0.729, u(0) = 0.9994

peso   1: collassano 5 corse su 10 (al 95%, fra 24% e 76%)
          riuscite: la migliore sbaglia di 0.005, la mediana di 0.007
peso 100: collassano 5 corse su 10 (al 95%, fra 24% e 76%)
          riuscite: la migliore sbaglia di 0.154, la mediana di 0.250

rapporto fra i gradienti all'avvio: mediana 2.4, rovesciato in 4 semi su 20
```

Delle sei corse, le due con la loss di fisica più bassa sono le due sbagliate,
e sono anche quelle che restano più lontane dai sei attraversamenti dello zero
della soluzione vera: ne fanno uno e quattro, contro i cinque o sei delle
altre, e solo il seme 42 li fa tutti. Fra le altre quattro corse la loss di
fisica torna a essere una guida sensata, perché le corse con la loss più bassa
sbagliano meno. Questo rende la trappola ancora più insidiosa: la loss è
informativa finché la rete sta risolvendo il problema giusto, e smette di
esserlo quando servirebbe, cioè quando la rete ha smesso di risolverlo.

I dieci semi dicono quanto spesso succeda: con il coefficiente a 100
collassano cinque corse su dieci, su un'equazione che si risolve a mano in
mezza pagina. Dieci corse sono poche, e la frazione vera sta fra un quarto e
tre quarti secondo l'intervallo di Wilson al 95%, e fra un quinto e quattro
quinti secondo l'intervallo esatto di Clopper e Pearson. Anche il limite
inferiore, però, vuol dire che fallisce una corsa su cinque.

Cambiare il coefficiente $\lambda_0$ non basta a evitare la trappola. Con
$\lambda_0 = 1$, sul seme 42, la loss di fisica scende a due centomillesimi,
quattrocento volte meno che con 100, e verrebbe da concludere che il risultato
è migliore. L'errore vero, invece, è $0{,}73$, quasi tre quarti dello
spostamento di partenza. Anche questa rete rispetta la partenza ($u_\theta(0) =
0{,}9994$), ma ha azzerato il residuo dove veniva controllata e l'ha lasciato
crescere altrove: sulla griglia fitta la sua loss di fisica vale $2{,}8$, più
di centomila volte quella sui duecento punti.

Sui dieci semi le corse che collassano sono cinque sia con $\lambda_0 = 1$ sia
con $\lambda_0 = 100$, e fra quelle riuscite l'errore mediano è di sette
millesimi con 1 e di un quarto con 100. Su questo problema, quindi, il
coefficiente non garantisce la strada giusta, e quando la strada è giusta
peggiora la precisione. Qui manca anche la ragione che di solito lo
giustifica, lo squilibrio fra i gradienti dei due termini: all'avvio il
rapporto fra le loro ampiezze medie ha mediana 2,4, e in quattro semi su
venti è rovesciato.

Ne seguono tre indicazioni pratiche. La prima è che [in una PINN il valore
della loss non dice quanto è buona la soluzione]{.pt-matita}. In un problema
di apprendimento ordinario una loss che scende è una buona notizia; qui la
loss di fisica può scendere mentre la rete si allontana dalla risposta, e
nella loss che si sta minimizzando non c'è niente che lo segnali. Il
confronto con la soluzione vera, che abbiamo potuto fare qui, nei casi reali
non è possibile: se avessimo quella soluzione, non useremmo una PINN.

La seconda è che un risultato ottenuto con un solo seme non è affidabile. Per
lavorare seriamente con questi metodi bisogna almeno ripetere l'addestramento
con qualche seme diverso e guardare quanto le risposte si somigliano: quando la
risposta giusta non si conosce, è il primo controllo possibile.

La terza viene dalle due loss affiancate: la loss di fisica va
misurata anche dove la rete non è stata addestrata, su una griglia fitta o su
punti estratti di nuovo. È lo stesso motivo per cui, nei capitoli
sull'apprendimento, un modello si valuta su dati tenuti da parte e mai visti
durante l'addestramento: un punteggio calcolato sui dati di addestramento
misura anche quanto il modello si è adattato a quel particolare campione.
Esiste inoltre un rimedio poco costoso, **ricampionare** (*resampling*) i
punti di collocazione a ogni epoca, cioè estrarne di nuovi ogni volta, in modo
che la rete non possa adattarsi a un campione fisso. I punti si possono
estrarre in modo uniforme o da sequenze a bassa discrepanza, e anche
addensare dove il residuo resta più alto {cite}`lu2021deepxde`; ciascun punto
richiede una passata in avanti e una per ogni ordine di derivata, come nel
ciclo di addestramento della molla. Nel nostro esperimento i duecento punti
restano fissi dall'inizio alla fine, e per questo la scorciatoia si
vede a occhio nudo.

Niente di tutto questo smentisce il metodo, e non bisogna esagerare nel senso
opposto: su dieci semi, metà delle corse ricostruisce un'oscillazione smorzata
riconoscibile partendo da un punto e da una regola, e questo resta notevole.
Dire che il metodo «funziona», però, senza indicare con quale frequenza
riesce, non dà alcuna garanzia: su un problema da manuale, con soluzione nota,
tre parametri e una sola variabile, a separare la corsa riuscita da quella
fallita è il seme del generatore casuale. Per questo, nella sezione sui limiti,
la rassegna dei limiti è più lunga di quella delle applicazioni.

## Non unire i puntini, non calcolarli: una terza via

La PINN si colloca fra due metodi già incontrati: la regressione, che unisce
i puntini, e il solutore classico, che calcola la curva.

`````{tab} Elementare

La regressione della {doc}`sezione sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>` consiste nell'unire i
puntini: senza puntini non può nemmeno cominciare, e per disegnare questa curva
le sarebbero servite decine di misure sparse su tutti i 10 secondi. La nostra
rete non ha ricevuto nessuna misura, ma soltanto un punto di partenza e una
regola: la fisica ha fatto il lavoro dei dati. Il solutore classico visto in
apertura di capitolo, quello che nell'esempio del caffè avanza a piccoli passi,
sa calcolare la curva, ma la calcola su una griglia di istanti. Per i valori
intermedi interpola fra quelli che ha già (i solutori maturi lo fanno bene, non
tracciando semplicemente una retta fra due puntini). [La PINN invece
restituisce una funzione]{.pt-matita}: chiedile il valore a $3{,}7$ secondi, o
quanto sta salendo in quel punto, o le due cose in qualunque altro istante, e
risponde, perché ormai la soluzione è contenuta nella rete.

Su un problema così semplice il solutore è superiore in tutto: impiega
qualche centesimo di secondo contro i minuti dell'addestramento, e sbaglia di
$5 \cdot 10^{-11}$, cioè cinque centomiliardesimi, contro il nostro
$0{,}15$[^tolleranze]. Se vuoi la curva oltre i dieci secondi, al solutore
basta continuare ad avanzare, mentre la rete, fuori dal tratto su cui è stata
addestrata, produce valori arbitrari e va riaddestrata da capo. Il vantaggio
della PINN sta altrove, e comincia dove bisogna combinare dati e legge, come
nel problema inverso che viene subito dopo.

[^tolleranze]: Quei cinque centomiliardesimi non sono un record del metodo: a un
    solutore si dice in anticipo quanta precisione si vuole, e qui gliene
    abbiamo chiesta moltissima (`solve_ivp` di SciPy con `rtol=1e-10` e
    `atol=1e-12`). Lasciando `atol` al valore predefinito lo scarto sale a
    quasi due milionesimi; lasciandoli tutti e due, a un millesimo scarso, che
    resta più di cento volte sotto il nostro 0,15. Chi confronta due metodi
    deve dire anche quanta precisione ha chiesto a ciascuno: se lo tace, il
    confronto può cambiare di molti ordini di grandezza.

`````

`````{tab} Superiore

La regressione pura, che minimizza il solo termine dei dati, richiede $N_d$
grande e non garantisce nulla fra un campione e l'altro. Nella PINN il
residuo vincola $u_\theta$ nei punti di collocazione e, attraverso di essi,
con le riserve appena viste, l'intero dominio: bastano le condizioni
iniziali, e il termine di fisica agisce come una regolarizzazione informata
dalla legge.

Il confronto con un integratore classico (Eulero, Runge–Kutta) è diverso:
l'integratore discretizza il tempo con passo $h$, propaga la soluzione in
sequenza e offre garanzie di convergenza con errore $O(h^p)$, sotto le consuete
ipotesi di stabilità dello schema e di regolarità sufficiente della soluzione.
[La PINN sostituisce la propagazione con un'ottimizzazione globale non
convessa]{.pt-matita}, che non offre una garanzia paragonabile e su un problema
standard come questo costa ordini di grandezza in più; in compenso la soluzione
è *mesh-free* e continua, valutabile e derivabile in qualunque punto. Su
quest'ultimo vantaggio, però, non conviene insistere troppo: gli integratori a
passo adattivo offrono da decenni l’*output denso*, cioè un'interpolante di
ordine appena inferiore a quello del metodo, valutabile in qualunque istante.
Alla rete restano la derivabilità a ogni ordine e il fatto che lo stesso
impianto non cambia passando a più variabili o a un problema inverso.

Quanto alla storia, l'idea non nasce nel 2019, e nemmeno nel 1998. La loss
delle PINN nella forma scritta qui (un MLP che approssima la soluzione, il
residuo minimizzato nei punti di collocazione e le condizioni imposte come
penalità nella stessa funzione obiettivo) si deve a Dissanayake e Phan-Thien,
nel 1994 {cite}`dissanayake1994neural`. Reti neurali usate per risolvere
equazioni differenziali compaiono già in Lee e Kang, nel 1990, ma con un
impianto diverso: lì la rete non rappresenta la soluzione come funzione delle
coordinate, bensì minimizza l'errore di uno schema alle differenze finite già
discretizzato {cite}`lee1990neural`.

Nel 1998 Isaac Lagaris, Aristidis Likas e Dimitrios Fotiadis pubblicano la
variante che di solito viene citata come capostipite
{cite}`lagaris1998artificial`, e che va distinta perché è un metodo diverso:
Lagaris costruisce la soluzione di prova in modo che le condizioni iniziali e
al contorno siano soddisfatte *esattamente*, per costruzione, e resta da
minimizzare soltanto il residuo. Nel nostro problema basterebbe cercare la
soluzione nella forma $\hat{u}(t) = 1 + t^2\,u_\theta(t)$, che dà
$\hat{u}(0)=1$ e, derivando, $\hat{u}'(t) = 2t\,u_\theta + t^2 u_\theta'$,
quindi $\hat{u}'(0) = 0$ qualunque cosa faccia la rete, purché sia derivabile
(e una `tanh` lo è). Non c'è più nessun $\lambda_0$ da scegliere, e la
soluzione banale non è più raggiungibile.

Nella forma di Lagaris il vincolo è imposto *a priori*. La PINN, come la
formulazione del 1994, lo impone invece come penalità. È una scelta che
mantiene il metodo generale, perché una forma come quella di Lagaris va
riscritta per ogni geometria e ogni tipo di condizione; ha però un costo, come
abbiamo visto con il seme sfortunato e come mostra la sezione sui limiti.

Nel 1994 le derivate della rete andavano ricavate con formule scritte a mano,
caso per caso, e l'ottimizzazione girava sulle CPU dell'epoca: per questo
l'idea rimase di nicchia per un quarto di secolo. Quando Maziar Raissi, Paris
Perdikaris e George Karniadakis la rilanciano nel 2019
{cite}`raissi2019physics` (avevano già usato il nome «physics-informed neural
networks» nei due preprint del 2017 da cui quel lavoro nasce), la novità non
è concettuale ma infrastrutturale. Nel frattempo sono diventate disponibili
le GPU per l'addestramento e la differenziazione automatica in modalità
inversa, offerta da librerie generali: i lavori originali usano TensorFlow,
mentre qui usiamo PyTorch {cite}`paszke2019pytorch`, con le due chiamate a
`torch.autograd.grad` della molla.

`````

## Il problema inverso, in poche righe di codice

Resta la variante promessa in apertura di capitolo, quella su cui le PINN
hanno costruito il loro successo. Finora abbiamo percorso la strada in un
verso, dalla legge nota alla curva. Ora la percorriamo nel verso opposto,
dalla curva osservata a una parte della legge, e per questo il problema si
chiama **problema inverso** (*inverse problem*).

La molla è chiusa dentro una scatola e non ne conosciamo la rigidezza $k$; in
compenso un sensore ci fornisce 25 misure della posizione, equispaziate lungo i
dieci secondi e affette, come ogni misura reale, da un rumore casuale di
ampiezza tipica $0{,}05$, cioè un ventesimo dello spostamento iniziale. Il
sensore in realtà non esiste: abbiamo generato noi le 25 misure, prendendo la
formula esatta con $k = 4$ e aggiungendo il rumore, perché è l'unico modo di
sapere, alla fine, se la stima è corretta. Nel codice cambia poco. Il parametro
da stimare va creato e consegnato all'ottimizzatore, nel residuo prende il
posto di $k$, e nella loss entra il termine dei dati:

```{code-block} python
:class: pt-non-eseguibile

# k non lo conosciamo piu': diventa un parametro da apprendere
k_appreso = nn.Parameter(torch.tensor(1.0))   # partenza volutamente sbagliata

ottimizzatore = torch.optim.Adam(
    list(rete.parameters()) + [k_appreso], lr=1e-3
)

# nel ciclo di addestramento: il residuo usa il k appreso...
residuo = m * u_tt + c * u_t + k_appreso * u
# ...e accanto alla fisica c'e' il termine dati sulle misure rumorose
loss_dati = ((rete(t_oss) - u_oss) ** 2).mean()
loss = loss_fisica + 100.0 * loss_dati
```

dove `t_oss` e `u_oss` sono le colonne con gli istanti e le misure. Il
programma completo, con la generazione delle misure e due semi diversi,
richiede due addestramenti, cioè qualche minuto su CPU:

```{code-block} python
:class: pt-lento

def problema_inverso(seme, epoche=30_000):
    """La molla nella scatola chiusa: k si impara insieme alla curva."""
    torch.manual_seed(seme)
    rete = nn.Sequential(
        nn.Linear(1, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 32), nn.Tanh(),
        nn.Linear(32, 1),
    )
    t_c = 10.0 * torch.rand(200, 1)
    t_c.requires_grad_(True)
    # 25 misure equispaziate: la formula esatta con k = 4, piu' rumore
    t_oss = torch.linspace(0.0, 10.0, 25).reshape(-1, 1)
    t_np = t_oss.numpy()
    u_vera = torch.tensor(np.exp(-gamma * t_np) * (
        np.cos(omega_d * t_np) + (gamma / omega_d) * np.sin(omega_d * t_np)
    ), dtype=torch.float32)
    u_oss = u_vera + 0.05 * torch.randn(25, 1)

    k_appreso = nn.Parameter(torch.tensor(1.0))
    ottimizzatore = torch.optim.Adam(
        list(rete.parameters()) + [k_appreso], lr=1e-3
    )
    for _ in range(epoche):
        ottimizzatore.zero_grad()
        u = rete(t_c)
        u_t = torch.autograd.grad(u, t_c, torch.ones_like(u),
                                  create_graph=True)[0]
        u_tt = torch.autograd.grad(u_t, t_c, torch.ones_like(u_t),
                                   create_graph=True)[0]
        loss_fisica = ((m * u_tt + c * u_t + k_appreso * u) ** 2).mean()
        loss_dati = ((rete(t_oss) - u_oss) ** 2).mean()
        (loss_fisica + 100.0 * loss_dati).backward()
        ottimizzatore.step()

    t_griglia = torch.tensor(t_test, dtype=torch.float32).reshape(-1, 1)
    with torch.no_grad():
        errore = np.abs(rete(t_griglia).squeeze().numpy() - u_esatta).max()
    rumore = (u_oss - u_vera).abs().max().item()
    return k_appreso.item(), errore, rumore

for seme in (42, 7):
    k_stimato, errore_inv, rumore = problema_inverso(seme)
    print(f"seme {seme:2d}: k stimato {k_stimato:.2f}, scarto massimo "
          f"{errore_inv:.3f}, misura peggiore {rumore:.3f}")
```

```text
seme 42: k stimato 3.95, scarto massimo 0.064, misura peggiore 0.114
seme  7: k stimato 3.76, scarto massimo 0.067, misura peggiore 0.122
```

Nel ciclo non c'è più la `loss_iniziale`: a fare da ancoraggio non sono più
le condizioni di partenza ma le 25 misure, e il loro termine prende il posto
di quello sulla partenza, coefficiente compreso.

Il metodo resta lo stesso. La rigidezza $k$ è un parametro in più accanto ai
pesi, e Adam lo aggiorna con la stessa regola, a partire dalla derivata
$\partial\mathcal{L}/\partial k$ che la backpropagation calcola insieme ai
gradienti della rete. La curva e la legge si correggono nello stesso ciclo,
finché non concordano con le osservazioni.

Partendo dal valore volutamente sbagliato $k = 1$, la stima arriva vicino al
valore vero $k = 4$, quello con cui avevamo generato le misure. Con il seme 42
(venticinque istanti equispaziati da 0 a 10 secondi, estremi compresi; rumore
gaussiano di scarto tipico 0,05, estratto dopo i punti di collocazione;
trentamila epoche) la stima si ferma a $3{,}95$, e per arrivarci la rete
ricostruisce l'intera traiettoria: la rigidezza della molla, che nessuno ha
misurato, si ottiene come sottoprodotto dello stesso addestramento. Con il seme
7, che cambia l'inizializzazione della rete, i punti di collocazione e il
rumore delle misure, la stima si ferma a $3{,}76$: una sola corsa non basta a
fare una misura, e nemmeno due.

Il problema inverso mostra anche un fatto inatteso: la traiettoria
ricostruita è più accurata di quella ottenuta conoscendo tutta la legge,
benché il problema sia il più difficile dei due. Lo scarto massimo dalla curva
vera è $0{,}064$, e $0{,}067$ con il seme 7, contro lo $0{,}15$ ottenuto con
le condizioni iniziali. Il motivo sta tutto nella disposizione degli
ancoraggi. Prima la rete aveva un solo punto fermo, l'istante zero, e più si
andava avanti nel tempo più era libera di allontanarsi dalla soluzione; qui ha
venticinque misure distribuite su tutto l'intervallo, che la vincolano fino in
fondo. Sono poche e rumorose, ma sono *dappertutto*.

Restano due dubbi legittimi. Con venticinque punti distribuiti su tutta la
curva, non basterebbe unirli? E se la legge è nota a meno di un numero, non
basterebbe cercare quel numero direttamente, come si fa da sempre, adattando
ai dati il moto della molla calcolato da un solutore classico? Entrambe le
prove richiedono pochi secondi, e si possono ripetere su cento estrazioni del
rumore invece che su due:

```python
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

t_mis = np.linspace(0.0, 10.0, 25)                 # i 25 istanti delle misure
u_vera_mis = np.exp(-gamma * t_mis) * (
    np.cos(omega_d * t_mis) + (gamma / omega_d) * np.sin(omega_d * t_mis)
)

def molla(t, rigidezza, u0, v0):
    """Il moto della molla, integrato con un solutore classico."""
    moto = lambda _, y: [y[1], -(c * y[1] + rigidezza * y[0]) / m]
    sol = solve_ivp(moto, (0.0, 10.0), [u0, v0], t_eval=t,
                    rtol=1e-6, atol=1e-8)
    return sol.y[0]

rng = np.random.default_rng(0)
k_mq, err_mq, err_curva = [], [], []
for _ in range(100):
    u_mis = u_vera_mis + 0.05 * rng.standard_normal(25)
    # minimi quadrati sul modello fisico: incogniti k, u(0) e u'(0),
    # partendo da k = 1 come la PINN
    stima = least_squares(lambda p: molla(t_mis, *p) - u_mis,
                          x0=[1.0, u_mis[0], 0.0]).x
    k_mq.append(stima[0])
    err_mq.append(np.abs(molla(t_test, *stima) - u_esatta).max())
    # una curva morbida per i 25 punti, che della legge non sa niente
    curva = CubicSpline(t_mis, u_mis)(t_test)
    err_curva.append(np.abs(curva - u_esatta).max())

k_mq, err_mq = np.array(k_mq), np.array(err_mq)
print(f"curva per i punti: scarto massimo mediano {np.median(err_curva):.3f}")
print("minimi quadrati sul modello della molla:")
print(f"  scarto massimo mediano {np.median(err_mq):.3f}, "
      f"sotto {np.quantile(err_mq, 0.9):.3f} in 90 sorteggi su 100")
print(f"  k mediano {np.median(k_mq):.2f}, in 90 sorteggi su 100 fra "
      f"{np.quantile(k_mq, 0.05):.2f} e {np.quantile(k_mq, 0.95):.2f}")
print(f"  fermi su una frequenza sbagliata: {(k_mq < 3).sum()} su 100")
```

```text
curva per i punti: scarto massimo mediano 0.112
minimi quadrati sul modello della molla:
  scarto massimo mediano 0.033, sotto 0.059 in 90 sorteggi su 100
  k mediano 3.99, in 90 sorteggi su 100 fra 3.91 e 4.09
  fermi su una frequenza sbagliata: 1 su 100
```

Unire i puntini con una curva morbida lascia uno scarto massimo attorno a
$0{,}11$, pari all'errore delle misure peggiori: chi si limita a questo ne
ricopia anche gli errori, e non può diventare più preciso dei puntini che ha.
La PINN, con $0{,}064$ e $0{,}067$, scende sotto l'errore massimo delle misure
che le sono state date: nel punto in cui sbaglia di più, sbaglia meno di quanto
sbagli il sensore nella sua misura peggiore. Fra tutte le curve che passano
vicino a quei venticinque punti, infatti, la legge mantiene soltanto quelle che
una molla potrebbe percorrere, e scarta le altre, rumore compreso.

Il confronto che conta davvero, però, è il secondo. L'adattamento ai minimi
quadrati del modello della molla, con le stesse tre incognite che la PINN di
fatto ricava (la rigidezza, la posizione e la velocità di partenza), fa meglio
sotto entrambi gli aspetti. Il suo scarto massimo mediano è la metà di quello
della PINN, e in novanta estrazioni su cento resta sotto quello di entrambe le
corse della PINN (che sono due soltanto, contro cento estrazioni: il confronto
è indicativo). Anche la rigidezza stimata, in novanta estrazioni su cento, cade
fra $3{,}91$ e $4{,}09$, un intervallo da cui il $3{,}76$ del seme 7 resta
fuori. Nemmeno questo metodo è infallibile, perché il problema non è convesso
e, partendo da $k = 1$, ogni tanto si ferma su una frequenza sbagliata; ma su
un problema con tre incognite e un solutore a disposizione rimane superiore
alla PINN.

Il vantaggio della rete sta altrove: [lo stesso impianto si applica senza
modifiche quando l'incognita è un campo intero invece di tre
numeri]{.pt-matita}, o quando l'equazione è alle derivate parziali e un
adattamento come questo richiederebbe un solutore, e il relativo aggiunto,
scritti su misura.

`````{tab} Elementare

Questa volta allo studente non si dice da dove parte la molla, e nemmeno
quanto è dura. Riceve venticinque puntini segnati da un sensore un po’
impreciso, ciascuno spostato in su o in giù di circa un ventesimo dello
spostamento di partenza, e la regola della molla con uno spazio vuoto al
posto della rigidezza. Lo studente disegna una curva e scrive un numero nello
spazio vuoto; il professore assegna i voti come prima, controllando la regola
nei suoi istanti, e ora anche la distanza dai venticinque puntini, che
prendono il posto della partenza. A ogni consegna lo studente ritocca insieme
la curva e il numero.

Il numero si può trovare perché la curva lo rivela: una molla più dura
oscilla più in fretta, e i puntini mostrano quanto in fretta oscilla questa.
Se i puntini fossero tutti sullo zero, nessun numero nello spazio vuoto
sarebbe migliore di un altro.

Un compagno che si limitasse a unire i puntini con un tratto morbido copierebbe
anche gli errori del sensore, gobba per gobba. Lo studente invece non li copia:
una gobba che nessuna molla farebbe gli fa perdere punti sulla regola, e
togliendola elimina anche buona parte dell'errore.

In classe c'è però un terzo compagno, il più bravo. Sa già disegnare il moto di
qualunque molla, purché gli si dica quanto è dura, da dove parte e con che
velocità, e prova valori diversi per questi tre numeri finché il disegno non
passa vicino ai puntini. Fa meglio dello studente, anche se ogni tanto,
partendo da una molla troppo morbida, si ferma su un'oscillazione sbagliata. Il
suo metodo, però, funziona soltanto finché mancano pochi numeri e c'è già un
programma che sa disegnare il moto. Quando a mancare è una mappa intera, come
la pressione in ogni punto di un'arteria, lo studente fa lo stesso lavoro di
sempre, mentre il compagno bravo deve farsi scrivere un programma nuovo.

`````

`````{tab} Superiore

Il problema risolto è
$\min_{\theta,k}\ \frac{1}{N_c}\sum_j r_{\theta,k}(t_j)^2 +
\frac{\lambda_d}{N_d}\sum_i \big(u_\theta(t_i) - \tilde u_i\big)^2$, con
$r_{\theta,k} = m\,u_\theta'' + c\,u_\theta' + k\,u_\theta$, $\lambda_d = 100$
e $\tilde u_i$ le misure rumorose. La derivata del termine di fisica rispetto
a $k$ è $\frac{2}{N_c}\sum_j r_{\theta,k}(t_j)\,u_\theta(t_j)$, e si ottiene
con la stessa backward dei pesi. Le condizioni iniziali non sono imposte:
$u_0$ e $v_0$ diventano di fatto incognite, fissate dai dati. Il parametro è
identificabile perché la soluzione dipende da $k$ attraverso
$\omega_d = \sqrt{k/m - \gamma^2}$, e su dieci secondi tre oscillazioni
abbondanti ne fissano il periodo; con dati che non oscillano, come quelli di
una molla ferma a riposo, il residuo si annullerebbe per ogni $k$.

Il termine di fisica agisce come una proiezione dei dati sulla varietà a tre
dimensioni delle soluzioni dell'equazione, parametrizzata da $(k, u_0, v_0)$.
L'interpolante cubica, che ignora questa varietà, ha uno scarto massimo vicino
all'errore della misura peggiore, mentre la PINN scende al di sotto.

Il termine di paragone corretto è però la stima parametrica,
$\min_{k,u_0,v_0}\sum_i \big(u(t_i;\,k,u_0,v_0) - \tilde u_i\big)^2$, con $u$
calcolata da un integratore (RK45 in `solve_ivp`) e la minimizzazione affidata
a un metodo a regione di fiducia (`least_squares`). Sotto rumore gaussiano
indipendente è lo stimatore di massima verosimiglianza, e su questi dati
dimezza lo scarto della PINN e concentra $\hat k$ attorno a 4. Il suo punto
debole è la non convessità in $k$, comune a ogni stima di una frequenza: la
somma dei quadrati ha minimi locali a frequenze sbagliate, e partendo da $k =
1$ una piccola frazione delle corse vi si ferma. La PINN risente della non
convessità in un'altra forma, la varianza fra semi ($3{,}95$ contro $3{,}76$),
a cui contribuisce anche il rumore diverso delle misure. Il suo vantaggio è
strutturale: quando l'incognita è un campo (una diffusività
$\alpha(\mathbf{x})$, una sorgente), la stima parametrica diventa un problema
vincolato da una PDE, che si risolve con il metodo dello stato aggiunto e un
solutore scritto su misura {cite}`plessix2006adjoint`, mentre per la PINN il
problema resta lo stesso, non vincolato.

`````

Le modifiche al codice sono poche, ma aprono la strada a problemi molto
diversi: quelli del medico legale che risale all'ora del decesso, del
geofisico che deduce la struttura del sottosuolo dalle onde sismiche,
dell'ingegnere che stima l'usura di un componente dai sensori. È la famiglia
di problemi in cui le PINN sono più naturali, e da qui parte la
{doc}`sezione su dove la fisica aiuta e dove no </PINN/applicazioni-limiti>`,
con l'avvertenza che il campo in cui le PINN rendono di più non è
necessariamente quello in cui sono il metodo migliore.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il meccanismo che finora indicava di quanto ritoccare ciascun peso sa
  calcolare anche, senza approssimazioni, quanto la curva della rete sale o
  scende in un istante e quanto in fretta cambia quella pendenza. La rete
  diventa così una curva liscia, alla quale si può chiedere di rispettare una
  regola.
- Il punteggio da abbassare somma due voci: le violazioni della regola negli
  istanti di controllo estratti a caso (i punti di collocazione) e gli scarti
  sulla partenza, cioè sul punto e sulla pendenza da cui la curva parte; dove
  conta anche lo spazio, come nella sbarra che si scalda, si aggiunge il
  comportamento ai bordi. Di solito alla partenza si dà più peso, qui cento
  volte quello dell'altra voce. Su dieci corse, però, con il peso cento e con
  il peso uno la rete sbaglia strada lo stesso numero di volte, cinque, e fra
  le corse riuscite quelle con il peso uno arrivano molto più vicine alla curva
  vera: quel peso si sceglie per tentativi, e non garantisce la strada giusta.
- La curva deve essere liscia: se è fatta di segmenti dritti attaccati uno dopo
  l'altro, come quelli prodotti dalla ReLU, non ha curvatura da nessuna parte,
  e il professore non vede più la parte più importante della regola. Per questo
  qui si torna alla vecchia S centrata nello zero, la tanh.
- Il meccanismo deve registrare anche i propri calcoli (`create_graph=True`),
  perché la pendenza appena calcolata serve altre due volte: per ricavarne la
  curvatura e per far arrivare la correzione fino ai pesi. Per questo un'epoca
  di addestramento di una PINN dura più di una normale.
- La molla con attrito (massa 1, attrito 0,4, rigidezza 4) compie
  un'oscillazione ogni 3,16 secondi, e dopo 10 secondi la sua ampiezza è scesa
  al 13,5%. La rete ne ricostruisce bene la prima metà senza aver mai visto un
  solo valore della soluzione oltre la partenza. La precisione, però, non è
  quella che la loss lascerebbe credere. Lo scarto dalla curva vera arriva a
  0,15, cioè al 15% dello spostamento di partenza, e nella seconda metà
  dell'intervallo, lontano dall'unico ancoraggio, è più del doppio che nella
  prima (0,07 sui primi cinque secondi, 0,15 sugli ultimi). Alla fine
  dell'intervallo l'oscillazione vera è ormai grande quanto lo scarto, e lì la
  rete ha smesso di seguirla.
- La lezione principale è che un punteggio basso non garantisce una risposta
  giusta. Le corse con il punteggio migliore possono essere quelle che
  sbagliano di più: rispettano la regola dove il professore guarda e non la
  rispettano fra un controllo e l'altro, fino a spegnere del tutto
  l'oscillazione. Su dieci corse dello stesso programma metà finiscono
  così, e per accorgersene bisogna controllare la regola anche dove il
  professore non guarda, e ripetere l'addestramento più di una volta.
- Alla fine si ottiene una curva intera, non una tabella di valori: le si può
  chiedere il valore a 3,7 secondi, o quanto sta salendo in quel punto, e lo
  stesso in qualunque altro istante. Anche un solutore maturo, però, dà bene
  il valore fra due istanti calcolati; alla rete resta il vantaggio della
  curva liscia, con le sue pendenze.
- Problema inverso: se manca una parte della regola (quanto è rigida la
  molla), quella parte diventa un numero in più che l'addestramento corregge
  insieme alla curva, purché le misure ne portino traccia (una molla più dura
  oscilla più in fretta). Sono allora le misure a fare da ancoraggio al posto
  della partenza, e la regola elimina buona parte del loro rumore. Quando però
  mancano pochi numeri e c'è già un programma che sa disegnare il moto,
  cercare direttamente quei numeri dà risultati migliori; il campo d'impiego
  delle PINN comincia dove a mancare è una mappa intera.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La differenziazione automatica, usata finora rispetto ai pesi e applicata ora
  all'ingresso (con `create_graph=True` per poter derivare ancora), calcola in
  modo esatto le derivate della rete $u_\theta$, alla quale si può così imporre
  un'equazione differenziale.
- La loss di una PINN somma la media dei quadrati dei residui sui punti di
  collocazione (il termine di fisica) e gli scarti sulle condizioni iniziali e
  al contorno (più gli eventuali dati), con coefficienti sugli ancoraggi da
  scegliere per tentativi: sull'oscillatore $\lambda_0 = 100$ non riduce le
  corse che collassano rispetto a $\lambda_0 = 1$, e peggiora la precisione.
  L'errore è controllato dall'integrale di $|r_\theta|$ su tutto il dominio,
  mentre la loss conosce il residuo soltanto nei punti di collocazione.
- Si usa `tanh` e non ReLU: la ReLU ha derivata seconda nulla quasi ovunque e
  renderebbe il residuo cieco al termine principale dell'equazione; in generale
  basta che l'attivazione abbia tante derivate continue quante ne indica
  l'ordine dell'operatore.
- Il dettaglio pratico decisivo è `create_graph=True`, che mantiene
  derivabile la derivata, così da poter calcolare $u''$ e far passare
  `backward()` attraverso il residuo.
- Sull'oscillatore smorzato ($m=1$, $c=0{,}4$, $k=4$) la PINN si avvicina alla
  soluzione analitica $u(t)=e^{-0{,}2t}(\cos\omega_d t +
  0{,}1005\,\sin\omega_d t)$, $\omega_d=\sqrt{3{,}96}$, senza aver visto un
  solo dato oltre alle condizioni iniziali. Lo scarto massimo, però, è di
  $\approx 0{,}15$ e non di $10^{-3}$, ed è concentrato nella coda
  dell'intervallo.
- Una loss di fisica piccola non implica una soluzione corretta. Su sei semi,
  le due corse con $\mathcal{L}_{\text{fisica}}$ più bassa sono quelle con
  l'errore più grande: $u \equiv 0$ annulla il residuo dell'equazione omogenea,
  e $\lambda_0=100$ dà più peso alla partenza, che quella scorciatoia viola, ma
  non basta a vietarla. Su dieci semi collassano cinque corse (al 95%, con
  l'intervallo di Wilson, una frazione fra 0,24 e 0,76). In pratica servono più
  semi e la loss di fisica misurata anche fuori dai punti di collocazione, e
  non ci si deve mai fidare della sola loss.
- L'idea risale al 1994 {cite}`dissanayake1994neural` (vincolo *soft*, cioè
  penalità nella loss), con antecedenti nel 1990 {cite}`lee1990neural`; il
  lavoro di Lagaris del 1998 {cite}`lagaris1998artificial` è la variante a
  vincolo *hard*. La diffusione del 2019 {cite}`raissi2019physics` arriva
  quando la differenziazione automatica in librerie generali e le GPU rendono
  il metodo praticabile.
- Problema inverso: un coefficiente trasformato in `nn.Parameter` si stima
  insieme alla soluzione da poche misure rumorose, purché sia identificabile.
  Con tre incognite e un integratore a disposizione, però, l'adattamento ai
  minimi quadrati del modello fa meglio della PINN, il cui vantaggio è
  l'uniformità dell'impianto quando l'incognita è un campo.
```

`````
