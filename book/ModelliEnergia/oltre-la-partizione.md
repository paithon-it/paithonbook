---
titolo_ricerca: "Funzione di partizione: come aggirarla"
descrizione: "Tre modi di evitare la funzione di partizione nei modelli a
  energia: campionare il paesaggio, imparare lo score, trasformare il problema
  in un sì o no."
---
# Oltre la partizione: tre modi di aggirare $Z$

La macchina di Boltzmann ha lasciato in eredità un problema: la funzione di
partizione $Z$, cioè la somma su *tutte* le configurazioni possibili. Da $Z$
dipende tutto il resto, perché è il numero che trasforma l'energia di una
configurazione nella sua probabilità. Quando l'energia è scelta senza vincoli
sull'architettura e lo spazio ha alta dimensione, questa somma non si può
calcolare, e l'ostacolo è insuperabile, non una delle tante difficoltà
tecniche. Per questo i modelli della {doc}`verosimiglianza esatta
</VerosimiglianzaEsatta/overview>` lo evitano proprio imponendo dei vincoli
alla forma della rete.

Consideriamo, ad esempio, una rete di venticinque neuroni accesi o spenti, come
quella della memoria associativa. Le sue configurazioni sono trentatré milioni
($2^{25} = 33\,554\,432$), e in questo caso $Z$ si calcola davvero: per
percorrerle tutte, valutare l'energia di ciascuna e sommare, un computer
qualunque impiega meno di un minuto.

Se ne aggiungiamo altri settantacinque, i neuroni diventano cento, e il numero
delle loro configurazioni ha trentuno cifre ($2^{100} \approx 1{,}27 \times
10^{30}$). Anche supponendo che quel computer diventi mille volte più veloce,
fino a valutare un miliardo di configurazioni al secondo, per percorrerle tutte
servirebbero circa $4 \times 10^{13}$ anni, quasi tremila volte l'età
dell'universo.

Eppure cento neuroni accesi o spenti bastano appena a descrivere un'immagine in
bianco e nero di dieci pixel per dieci, molto meno di una fotografia. Il costo
del calcolo raddoppia a ogni neurone aggiunto, cioè cresce come $2^N$, e nessun
miglioramento dell'hardware può recuperare trenta ordini di grandezza. Di
conseguenza, per un'energia qualunque in alta dimensione, [un metodo che deve
calcolare $Z$ è escluso in partenza]{.pt-matita}.

`````{tab} Elementare

Torna alla carta in rilievo dell'apertura, dove tutte le risposte possibili
stanno una accanto all'altra, e considera quanto è grande: quanto un
continente. Su quel continente piove. L'acqua scende e si raccoglie in basso,
quindi le valli si riempiono e le cime restano asciutte, e la pioggia raccolta
è la probabilità. Quanta pioggia raccoglie una valle dipende da due cose, da
quanto è profonda e da quanto è larga. Un pozzo strettissimo può essere
profondissimo e raccogliere pochissima acqua, mentre una conca larga e appena
accennata può raccoglierne molta.

Per confrontare due punti basta guardare le loro altezze. Per dire invece che
una valle raccoglie «il 30% di tutta la pioggia che cade sul continente»
bisogna aver percorso il continente intero, valle per valle, e misurato tutta
la pioggia che vi cade. Quella misura è la funzione di partizione: è il numero
che trasforma un'altezza in una percentuale.

Ma perché serve misurare il continente? Un modello a energia, per imparare,
deve fare due interventi sul paesaggio: scavarlo dove stanno i dati veri e
rialzarlo dove il modello immagina cose che non esistono. Sono la veglia e il
sogno della macchina di Boltzmann, chiamati con altri nomi.

Il primo intervento è facile, perché i dati veri li abbiamo già. Il secondo no:
per sapere che cosa il modello immagina bisogna prima fargli produrre qualcosa,
e per produrlo *nelle proporzioni giuste* sembra necessario conoscere il
continente intero. Al secondo intervento, però, non si può rinunciare: se il
modello si limitasse a scavare, troverebbe subito una scorciatoia, cioè
abbassare il paesaggio dappertutto e dire di sì a qualunque cosa gli si
presenti.

Il continente è grande quanto l'insieme di tutte le immagini possibili, e
percorrerlo per intero non si può. Restano tre strade. La prima è *campionarlo*:
mandare esploratori a caso e accontentarsi di ciò che riportano. La seconda è
*evitarlo*, descrivendo il paesaggio con le pendenze invece che con le
percentuali, cioè con una descrizione locale, che non richiede nessuna misura
d'insieme. La terza è *aggirarlo*: sostituire la domanda «quanto è probabile
questo?» con la domanda «questo viene dai dati o l'ho inventato io?». A questa
si risponde con un sì o con un no, e da trent'anni sappiamo addestrare un
classificatore a dare risposte di questo tipo. Delle tre strade, la prima è la
più sorprendente: se gli esploratori camminano secondo la regola adatta, a lungo
andare le proporzioni giuste emergono da sole, e quel «sembra necessario» si
rivela infondato.

`````

`````{tab} Superiore

Poniamo $T = 1$, così che $Z$ dipenda soltanto dai parametri: $Z(\theta)$. La
difficoltà sta nel gradiente della log-verosimiglianza. Da
$p_\theta(\mathbf{x}) = e^{-E_\theta(\mathbf{x})}/Z(\theta)$ segue $\log
p_\theta(\mathbf{x}) = -E_\theta(\mathbf{x}) - \log Z(\theta)$, il cui primo
addendo si deriva immediatamente. Il secondo è quello difficile, e il suo
gradiente si calcola così:

$$
\nabla_\theta \log Z(\theta)
= \frac{1}{Z(\theta)} \int \nabla_\theta e^{-E_\theta(\mathbf{x}')}\, d\mathbf{x}'
= - \int \underbrace{\frac{e^{-E_\theta(\mathbf{x}')}}{Z(\theta)}}_{=\ p_\theta(\mathbf{x}')}
\nabla_\theta E_\theta(\mathbf{x}')\, d\mathbf{x}'
= - \mathbb{E}_{\mathbf{x}' \sim p_\theta}\!\left[\nabla_\theta E_\theta(\mathbf{x}')\right].
$$

Il calcolo procede in tre passi. Nel primo si scambiano derivata e integrale,
il che è lecito per convergenza dominata se $\nabla_\theta e^{-E_\theta}$ è
dominata da una funzione integrabile in un intorno di $\theta$. Nel secondo si
deriva l'esponenziale. Nel terzo si riconosce che il rapporto rimasto sotto
integrale è la densità del modello: in questo modo un integrale su tutto lo
spazio diventa un valore atteso, che si può stimare per campionamento.
Sostituendo questo risultato nel gradiente della log-verosimiglianza si
ottiene:

$$
\nabla_\theta \log p_\theta(\mathbf{x})
= -\nabla_\theta E_\theta(\mathbf{x})
+ \mathbb{E}_{\mathbf{x}' \sim p_\theta}\!\left[\nabla_\theta E_\theta(\mathbf{x}')\right].
$$

Poiché la log-verosimiglianza si massimizza, i parametri si muovono nel verso
di questo gradiente. Il primo termine, la **fase positiva**, abbassa
l'energia sul dato osservato; il secondo, la **fase negativa**, la rialza sui
campioni *del modello*. Se si prende la media anche del primo termine rispetto
a $p_{\text{dati}}$, si ottiene la forma simmetrica «media sui dati meno media
sul modello», già incontrata nella macchina di Boltzmann.

Il termine problematico, dunque, non è $Z$ in sé ma quel valore atteso. Il
terzo passo lo ha reso stimabile, ma la stima resta difficile: richiede di
saper campionare da $p_\theta$, cioè dal modello che stiamo ancora
addestrando.

Il tutorial di LeCun {cite}`lecun2006tutorial` legge la stessa formula con il
linguaggio dell'energia: il termine contrastivo «solleva l'energia di ogni
risposta con una forza proporzionale alla sua verosimiglianza sotto il
modello», e tutte le tecniche di approssimazione (Monte Carlo, metodi
variazionali) si possono vedere come strategie diverse per scegliere quali
risposte sollevare. Le tre vie che seguono sono tre modi diversi di affrontare
la stessa domanda: quali risposte sollevare, e come?

`````

## Prima via: campionare il paesaggio

Se il calcolo esatto su tutto il paesaggio non si può fare, se ne può stimare il
risultato visitando soltanto alcune regioni: invece di calcolare, si campiona.
Il modo classico consiste nel far muovere uno stato sul paesaggio, un passo dopo
l'altro, con una regola che dipende soltanto dalla posizione attuale, e nel
registrare di tanto in tanto il punto raggiunto. Una successione di stati
costruita in questo modo è una {doc}`catena di Markov
</Matematica/catene-di-markov>`, e il metodo si chiama *Monte Carlo a catena di
Markov*, in sigla MCMC.

Se la regola ha $p_\theta$ come distribuzione stazionaria, la frazione di
tempo che la catena trascorre in una regione tende alla probabilità di quella
regione, e gli stati visitati dopo un periodo iniziale di assestamento formano
un campione di $p_\theta$. Si tratta però di un campione correlato: due stati
vicini lungo la catena si somigliano, e per ottenere la stessa precisione
servono più punti di quanti ne servirebbero se fossero estratti in modo
indipendente. Per questo, nella pratica, si fanno evolvere migliaia di catene
in parallelo, ciascuna indipendente dalle altre.

Quando gli stati non sono fatti di valori «acceso» e «spento» ma di numeri
reali, come in un'immagine vera, dove ogni pixel può assumere qualunque
sfumatura, la regola più usata porta il nome del fisico francese Paul Langevin.
Langevin la scrisse nel 1908 per descrivere il moto browniano, il tremolio di
un granello di polline sull'acqua sotto gli urti delle molecole
{cite}`langevin1908theorie`. Secondo questa regola, a ogni passo si scende
lungo la pendenza dell'energia e si aggiunge un po’ di rumore. Qui «rumore» non
ha a che fare con i suoni: indica una perturbazione casuale, diversa a ogni
passo.

Nelle due vie che seguono la stessa parola cambia significato: nella seconda
indica la perturbazione aggiunta di proposito a un dato vero, nella terza gli
esempi artificiali generati per il confronto.

`````{tab} Elementare

Una pallina che rotola in discesa finisce nel fondovalle più vicino e lì si
ferma: è la dinamica di Hopfield, che dà sempre la stessa risposta. Su un
tavolo che vibra, invece, la stessa pallina continua a scendere, perché la
pendenza c'è ancora, ma i sussulti la fanno anche risalire un po’, uscire
dalle conche e passare da una valle all'altra. Se la osservi a lungo e annoti
dove si trova, scopri che passa più tempo dove il paesaggio è basso e
pochissimo sulle cime. La frequenza con cui visita ogni punto *è* proprio la
probabilità che il paesaggio assegna a quel punto.

[Per muoversi, la pallina ha bisogno soltanto della pendenza locale, quella
sotto i suoi piedi]{.pt-matita}. La misura dell'intero continente, che non
sappiamo calcolare, serve a una cosa sola: dividere per il totale la pioggia di
ogni valle, cioè applicare in ogni punto lo stesso fattore.

Per capire perché quel fattore non conta, bisogna vedere come si passa
dall'altezza alla pioggia. Scendere di un gradino non aggiunge una quantità
fissa di pioggia: la moltiplica per un fattore fisso, sempre lo stesso. Se
ogni gradino in discesa raddoppia la pioggia, una valle che sta tre gradini più
in basso di un'altra ne raccoglie otto volte tanta, ovunque si trovino le due
valli. Letta al contrario, la stessa regola dice che salire di un gradino
dimezza la pioggia e salire di tre la divide per otto, in ogni punto del
continente.

Dividere tutta la pioggia per otto equivale allora ad alzare tutto il
paesaggio di tre gradini, e dividerla per un numero qualunque equivale ad
alzarlo dappertutto di una stessa quantità. E alzare l'intero paesaggio di
dieci metri non cambia nessuna salita e nessuna discesa. La
pallina, che sente soltanto il pendio sotto i piedi, non se ne accorgerebbe
nemmeno: per questo non ha bisogno di conoscere la misura del continente.

Il limite di questo metodo è il tempo. Se due valli sono separate da una
montagna alta, la pallina può restare intrappolata a lungo da una parte, e la
fotografia che ne ricavi è sbilanciata. L'attesa, poi, cresce molto più in
fretta dell'altezza: una collinetta dieci volte più alta si scavalca centinaia
di volte meno spesso.

Si parla di **alta dimensione** quando ogni punto è descritto da moltissimi
numeri. Un'immagine di dieci pixel per dieci è fatta di cento numeri, e
ognuno di essi è una direzione in cui l'immagine si può cambiare. Il suo
paesaggio non è una collina con un davanti e un dietro: ha cento direzioni
indipendenti, e quello di una fotografia vera ne ha milioni. In un
paesaggio così le valli sono separate da creste lunghissime e i passaggi
dall'una all'altra sono rarissimi, tanto che una pallina può vagare molto a
lungo senza trovarne uno. È il punto debole di tutta questa
famiglia di metodi.

`````

`````{tab} Superiore

La **dinamica di Langevin** genera una sequenza di stati

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \frac{\epsilon}{2}\, \nabla_{\mathbf{x}} E_\theta(\mathbf{x}_k) + \sqrt{\epsilon}\, \mathbf{z}_k,
\qquad \mathbf{z}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

dove $\epsilon > 0$ è il passo, che ha le dimensioni di un tempo e non di una
lunghezza, e $\mathbf{z}_k$ è il rumore gaussiano. Per $k \to \infty$, con
$\epsilon \to 0$ e $k\epsilon \to \infty$, la distribuzione di $\mathbf{x}_k$
converge a $p_\theta \propto e^{-E_\theta}$: il passo si accorcia, ma il tempo
totale percorso dalla catena deve crescere senza limite.

Il teorema richiede però anche alcune ipotesi sul paesaggio. Roberts e Tweedie
le hanno rese precise, e hanno mostrato fra l'altro che la diffusione può
convergere mentre la sua discretizzazione non converge affatto
{cite}`roberts1996exponential`. Un paesaggio semplicissimo, la doppia buca, ne
viola già una:
l'ipotesi che $\nabla_{\mathbf{x}} E_\theta$ sia globalmente lipschitziano, o
almeno che valga una condizione di dissipatività che mantenga la catena al
finito. Con $E(x) = (x^2-1)^2$ il gradiente cresce come $x^3$ e non è
lipschitziano, e a passo fissato la ricorsione diverge oltre una soglia:
$|1 - 2\epsilon(x^2-1)| > 1$, cioè $|x| > \sqrt{1 + 1/\epsilon}$, che per
$\epsilon = 0{,}01$ vale $10{,}05$. In assenza di rumore, partendo da
$10{,}00$ la ricorsione torna in una buca, mentre partendo da $10{,}05$
diverge, e in tredici passi esce dall'intervallo dei numeri rappresentabili in
doppia precisione.

In pratica la divergenza non si osserva mai, perché a quella distanza la densità
vale $e^{-9800}$; è comunque una divergenza vera e non un'approssimazione, e a
rigore quella catena è transiente. A passo fissato, come nel codice della doppia
buca e nella pratica degli EBM, la catena si assesta poi su una distribuzione
leggermente distorta, con un errore dell'ordine di $\epsilon$. Un test di
accettazione alla Metropolis (la variante MALA) eliminerebbe questo errore, ma
di solito vi si rinuncia per semplicità.

Si noti che nella ricorsione compare solo $\nabla_{\mathbf{x}} E_\theta$: la
costante $\log Z(\theta)$ non dipende da $\mathbf{x}$ e ha quindi gradiente
nullo, per cui [il campionamento non ha mai bisogno della
normalizzazione]{.pt-matita}. Anche dove le ipotesi valgono, tuttavia, la
convergenza può essere lentissima. Il tempo medio necessario per scavalcare una
barriera di altezza $\Delta E$ cresce come $e^{\Delta E}$ (è la legge di
Kramers {cite}`kramers1940brownian`), e di conseguenza, per campionare un
paesaggio con molte buche separate da barriere alte, servono tempi esponenziali
nell'altezza delle barriere.

La versione stocastica su minibatch, che sostituisce il gradiente esatto con
una sua stima, è la *stochastic gradient Langevin dynamics*
{cite}`welling2011bayesian`. È nata per campionare la distribuzione a
posteriori dei *parametri* ed è stata poi estesa direttamente al campionamento
dei dati. Ogni suo passo è una discesa di ampiezza dimezzata ($\epsilon/2$)
più un rumore di deviazione standard $\sqrt{\epsilon}$. Il $\tfrac12$ e la
radice fanno della ricorsione la discretizzazione di Eulero–Maruyama della
diffusione $d\mathbf{x} = -\tfrac12 \nabla_{\mathbf{x}} E_\theta\, dt +
d\mathbf{W}$, che ha $p_\theta$ come misura invariante.

Le due ampiezze non si possono confrontare direttamente, perché hanno
dimensioni diverse: la discesa va come $[\text{tempo}]$, il rumore come
$[\text{tempo}]^{1/2}$. Su un intervallo di tempo fissato i due contributi
restano dello stesso ordine, ed è precisamente per questo che il limite
continuo esiste. Nel lavoro di Welling e Teh, al decrescere del passo, diventa
trascurabile un'altra componente: il rumore del gradiente su minibatch, che va
come $\epsilon$ e scende al di sotto di quello iniettato. È in questo
regime che la catena passa senza soluzione di continuità dall'ottimizzazione
al campionamento.

Nella pratica degli EBM la catena si interrompe dopo poche decine di passi
(*short-run MCMC*) e, a ogni aggiornamento, la si fa ripartire dal rumore
{cite}`nijkamp2019learning` oppure da un serbatoio di campioni passati
{cite}`du2019implicit`. Il serbatoio discende direttamente dalla persistent
contrastive divergence delle {doc}`macchine di Boltzmann
</ModelliEnergia/boltzmann>`.

`````

Il paesaggio più semplice su cui vedere all'opera la dinamica di Langevin ha
due valli separate da una collinetta. In formula è l'energia a doppia buca
$E(x) = (x^2 - 1)^2$, che si calcola a mente: in $x = 1$ e in $x = -1$ la
parentesi vale zero, quindi anche l'energia vale zero, e questi sono i due
fondovalle; in $x = 0$ l'energia vale $(0^2-1)^2 = 1$, ed è la cima della
collinetta. Il codice colloca su questo paesaggio ventimila catene di Markov
(la variabile `catene`), le fa evolvere con la dinamica di Langevin e alla fine
osserva come si sono distribuite, senza aver mai calcolato $Z$.

Per verifica, calcola poi anche $Z$: in un paesaggio a una sola
dimensione si può fare, ed è l'unico modo per sapere se il campionamento ha
dato il risultato giusto. Nella tabella stampata, la colonna «campioni» indica
dove sono finite le catene e la colonna «esatto» dove sarebbero dovute finire.
Ogni riga raccoglie le catene finite in un tratto di paesaggio, ad esempio fra
$-0{,}5$ e $+0{,}5$, e un tratto di questo tipo si chiama **bin**.

```python
import numpy as np

rng = np.random.default_rng(0)

# Energia a doppia buca: minimi in x = -1 e x = +1, barriera in x = 0.
def energia(x):
    return (x**2 - 1.0)**2

def gradiente(x):            # dE/dx = 4x(x^2 - 1); lo score e' -gradiente
    return 4.0 * x * (x**2 - 1.0)

# Dinamica di Langevin: ventimila catene in parallelo, passi piccoli.
eps, passi, catene = 0.01, 2000, 20000
x = rng.normal(0.0, 2.0, size=catene)        # partenza qualsiasi
for _ in range(passi):
    x = x - 0.5 * eps * gradiente(x) + np.sqrt(eps) * rng.normal(size=catene)

# Verifica: p(x) = e^{-E(x)}/Z per quadratura numerica (si puo' fare in 1D).
griglia = np.linspace(-3, 3, 60001)
peso = np.exp(-energia(griglia))
Z = np.trapezoid(peso, griglia)
p_esatta = peso / Z

print(f"Z (quadratura)          = {Z:.4f}")
print(f"campioni |x| medio      = {np.abs(x).mean():.3f}")
print(f"esatto   |x| medio      = {np.trapezoid(np.abs(griglia)*p_esatta, griglia):.3f}")
print(f"frazione x>0 (campioni) = {(x > 0).mean():.3f}   (esatto 0.500)")
print()
print(" intervallo   campioni   esatto")
for a, b in [(-2.0, -1.5), (-1.5, -0.5), (-0.5, 0.5), (0.5, 1.5), (1.5, 2.0)]:
    emp = ((x >= a) & (x < b)).mean()
    m = (griglia >= a) & (griglia < b)
    ex = np.trapezoid(p_esatta[m], griglia[m])
    print(f" [{a:+.1f},{b:+.1f})    {emp:6.3f}   {ex:6.3f}")
```

```text
Z (quadratura)          = 1.9737
campioni |x| medio      = 0.822
esatto   |x| medio      = 0.827
frazione x>0 (campioni) = 0.497   (esatto 0.500)

 intervallo   campioni   esatto
 [-2.0,-1.5)     0.011    0.011
 [-1.5,-0.5)     0.380    0.379
 [-0.5,+0.5)     0.225    0.219
 [+0.5,+1.5)     0.373    0.379
 [+1.5,+2.0)     0.012    0.011
```

Le due colonne coincidono entro pochi millesimi: lo scarto più grande vale
0,006 e si trova in due righe, quella centrale e quella subito a destra. Le
catene hanno dunque ricostruito le proporzioni giuste senza che $Z$ sia mai
entrata nel ciclo.

Quei pochi millesimi, però, non sono dovuti soltanto al caso dell'estrazione:
contengono anche un errore sistematico, causato dalla discretizzazione. La
catena, infatti, non evolve in tempo continuo ma avanza a passi discreti, e
$\epsilon$ (nel codice `eps`) è la durata di ogni passo. Una sequenza di
incrementi finiti lascia uno scarto che nessun numero di catene, per quanto
grande, riesce a eliminare.

Separare i due effetti ripetendo le esecuzioni richiederebbe molto calcolo.
Con ventimila catene, due esecuzioni che si distinguono soltanto per
l'estrazione casuale danno su un bin valori lontani qualche millesimo, cioè
quanto l'effetto da misurare. La fluttuazione, inoltre, cala soltanto come la
radice quadrata del numero di esecuzioni: per dimezzarla ne servono quattro
volte tante.

In una dimensione, però, l'errore di discretizzazione si calcola esattamente,
senza far partire nemmeno una catena, come si è fatto per $Z$. Su una griglia
fine, la regola con cui la catena si sposta si scrive come una matrice, in cui
la riga di ogni punto dà la probabilità di passare da quel punto a ciascuno
degli altri. La distribuzione su cui la catena a passo $\epsilon$ si assesta
davvero è l'unica che questa matrice lascia invariata, il suo autovettore di
Perron.

```python
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs

energia = lambda x: (x**2 - 1.0)**2
gradiente = lambda x: 4.0 * x * (x**2 - 1.0)

# la distribuzione su cui la catena a passo eps si assesta: quella che la
# regola di transizione, scritta come matrice su una griglia fine, lascia ferma
griglia = np.linspace(-2.6, 2.6, 5201)
centro = (griglia >= -0.5) & (griglia < 0.5)
esatta = np.exp(-energia(griglia))
esatta /= esatta.sum()
for eps in (0.01, 0.002, 0.0005):
    media = griglia - 0.5 * eps * gradiente(griglia)
    K = np.exp(-(griglia[None, :] - media[:, None])**2 / (2 * eps))
    K[K < 1e-12] = 0.0
    K = sparse.csr_matrix(K / K.sum(1, keepdims=True))
    _, v = eigs(K.T, k=1, which="LM")
    p = np.abs(v[:, 0].real)
    p /= p.sum()
    scarto = p[centro].sum() - esatta[centro].sum()
    print(f"eps = {eps:<7} scarto sul bin centrale {scarto:+.5f}"
          f"   scarto/eps {scarto / eps:.3f}")
```

```text
eps = 0.01    scarto sul bin centrale +0.00357   scarto/eps 0.357
eps = 0.002   scarto sul bin centrale +0.00071   scarto/eps 0.353
eps = 0.0005  scarto sul bin centrale +0.00018   scarto/eps 0.352
```

Lo scarto è sempre positivo (il bin della barriera riceve più probabilità del
dovuto), e il suo rapporto con la durata del passo resta fra $0{,}35$ e
$0{,}36$ mentre il passo si accorcia di venti volte. Lo scarto, cioè, cala
quasi esattamente in proporzione al passo: con un passo cinque volte più corto
diventa circa cinque volte più piccolo, e si annulla soltanto nel limite di
passi di durata nulla.

L'errore si potrebbe eliminare anche in un altro modo, aggiungendo dopo ogni
passo un controllo che, come nella ricottura simulata, accetta la mossa sempre
oppure soltanto con una certa probabilità, secondo una regola tarata in modo
che le proporzioni finali siano esatte. È il test di accettazione di
Metropolis, al quale i modelli a energia rinunciano per semplicità.

Per $\epsilon = 0{,}002$ l'effetto vero vale sette decimillesimi, mentre i
risultati di una singola esecuzione fluttuano di più: l'effetto c'è sempre, ma
è più piccolo delle differenze fra un'estrazione e l'altra. In generale,
dunque, e non solo in questo esempio, un numero solo, anche se stampato con
quattro cifre, non dimostra niente se non si sa di quanto fluttua.

In questo esempio la stima converge per una ragione che non vale in generale.
La barriera fra le due buche è alta un'unità di energia, e con la temperatura
pari a uno la perturbazione casuale fa scavalcare alla catena un dislivello
simile di continuo. Quando la barriera si alza, però, la difficoltà di superarla
cresce molto più in fretta della sua altezza.

Per vederlo si moltiplica l'energia per un'altezza $h$, $E(x) = h\,(x^2 -
1)^2$, e si conta quante volte ventimila catene passano da una buca all'altra
in duemila passi, con $h = 1$ e con $h = 10$. Le catene partono per metà in
una buca e per metà nell'altra, perché con la collinetta alta dieci una
partenza lontana dalle buche, come nella prima simulazione, farebbe esplodere
la ricorsione. Il codice conta un passaggio solo quando la catena arriva in
fondo all'altra buca, oltre $\pm 0{,}8$: in questo modo i passi avanti e
indietro sulla cima non vengono scambiati per scavalcamenti.

```python
import numpy as np

def scavalcamenti(h, eps=0.01, passi=2000, catene=20000, seme=0):
    """Passaggi da una buca all'altra di E(x) = h (x^2 - 1)^2."""
    rng = np.random.default_rng(seme)
    x = rng.choice([-1.0, 1.0], size=catene)   # metà per buca
    lato = x.copy()                            # l'ultima buca toccata
    conta = 0
    for _ in range(passi):
        pendenza = 4.0 * h * x * (x**2 - 1.0)
        x = x - 0.5 * eps * pendenza + np.sqrt(eps) * rng.normal(size=catene)
        # si cambia lato solo arrivando in fondo all'altra buca, oltre ±0,8
        nuovo = np.where(x > 0.8, 1.0, np.where(x < -0.8, -1.0, lato))
        conta += int((nuovo != lato).sum())
        lato = nuovo
    return conta

basso, alto = scavalcamenti(1.0), scavalcamenti(10.0)
print(f"collinetta alta  1: {basso:6d} passaggi")
print(f"collinetta alta 10: {alto:6d} passaggi")
print(f"rapporto {basso / alto:.0f}; "
      f"legge di Kramers, e^9 / 10 = {np.exp(9) / 10:.0f}")
```

```text
collinetta alta  1:  58934 passaggi
collinetta alta 10:     70 passaggi
rapporto 842; legge di Kramers, e^9 / 10 = 810
```

Con la collinetta alta uno le catene passano da una buca all'altra quasi
sessantamila volte; con la collinetta alta dieci, soltanto settanta: quasi tre
ordini di grandezza in meno. È l'ordine di grandezza previsto dalla legge di
Kramers {cite}`kramers1940brownian`, secondo cui la frequenza degli
scavalcamenti cala come $e^{-\Delta E}$, cioè in modo esponenziale con
l'altezza della barriera. La legge vale a meno di un fattore che dipende da
quanto sono curvi il fondo della buca e la cima della collinetta. Qui $\Delta E
= h$ e quel fattore cresce come $h$, quindi passando da $h = 1$ a $h = 10$ la
frequenza cala di $e^{9}/10$, circa 810 volte. Settanta passaggi sono pochi, e
quel numero fluttua parecchio da un'estrazione all'altra, mentre il suo ordine
di grandezza resta lo stesso.

Se si alzasse ancora la collinetta, o si passasse a mille dimensioni, dove le
valli sono separate da creste lunghissime, la stessa procedura darebbe un
campione sbilanciato, e nessuno se ne accorgerebbe, perché in alta dimensione
la colonna «esatto» non si può calcolare.

## Seconda via: imparare lo score, non la probabilità

Se il campionamento è costoso perché deve riprodurre le probabilità, si può
cambiare bersaglio. Nel 2005 Aapo Hyvärinen propone di smettere di confrontare
*quanta* probabilità il modello assegna a ogni punto e di confrontare invece la
pendenza del paesaggio in quel punto {cite}`hyvarinen2005estimation`. Sembra un
dettaglio, ma libera il metodo dalla funzione di partizione: questa è un numero
solo, lo stesso in ogni punto, e un numero uguale dappertutto non ha pendenza,
per cui con il nuovo bersaglio sparisce.

`````{tab} Elementare

Un paesaggio si può descrivere in due modi a chi non lo vedrà mai. Puoi dirgli,
per ogni punto, «qui c'è il 3% della pioggia», ma per farlo devi aver misurato
tutto il continente. Oppure puoi dirgli «da qui si scende verso nord-est, con
questa pendenza»: è una descrizione tutta locale, che non richiede di conoscere
il continente. Eppure basta a ricostruire la forma del paesaggio. Ciò che si
perde, l'altezza del paesaggio nel suo insieme, non serve per produrre risposte.

Si perde però anche un'altra informazione. Se il continente è fatto di due
regioni separate da un deserto dove non piove mai, le pendenze descrivono
benissimo la forma di ciascuna regione, ma non dicono quanta pioggia riceva
l'una rispetto all'altra. Per confrontarle bisognerebbe camminare dall'una
all'altra, e una strada fra le due non c'è. Un modello che assegna alla prima
regione metà della pioggia e un modello che gliene assegna un decimo disegnano
esattamente le stesse pendenze. Quando i dati stanno in gruppi ben separati,
che è il caso normale, questi metodi sbagliano le proporzioni.

La carta è sempre la stessa, letta in due versi opposti: l'altezza è
l'energia, e dove il paesaggio scende la pioggia aumenta. La pendenza del
paesaggio, presa nel verso della discesa, è quella che il {doc}`capitolo sulla
diffusione </ModelliDiffusione/sde-e-ode>` chiamava punteggio, o *score*: la
freccia che in ogni punto indica da che parte la pioggia si fa più fitta.

La difficoltà arriva al momento di disegnare la carta. In ogni punto bisogna
controllare di quanto cambia la pendenza facendo un passo, e il controllo va
ripetuto in ogni direzione: su una collina le direzioni indipendenti sono due,
nel paesaggio di una fotografia sono un milione, e il lavoro diventa
interminabile.

Per evitare questo lavoro si sporcano i dati di proposito. Si prende un punto
vero, gli si dà una piccola spinta in una direzione a caso e si chiede da che
parte è arrivato. Chi indovina la spinta sta indicando la strada per tornare al
punto vero, e poiché i punti veri stanno nelle valli quella strada è la
discesa: per trovarla è bastato un solo controllo, non uno per ogni direzione.
Il limite è che la carta descrive il paesaggio come appare dopo la spinta, con
i dettagli fini smussati. Più la spinta è corta, più la carta è fedele, ma una
spinta ci deve sempre essere: per questo i generatori di immagini non ne usano
una sola, ma una scala di spinte.

`````

`````{tab} Superiore

Lo score di una densità è $s(\mathbf{x}) = \nabla_{\mathbf{x}} \log
p(\mathbf{x})$; qui la lettera $s$ indica lo score, e non ha niente a che
vedere con lo stato della rete di Hopfield. Per un modello a energia,

$$
\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x}) = -\nabla_{\mathbf{x}} E_\theta(\mathbf{x}),
$$

perché $\log Z(\theta)$ non dipende da $\mathbf{x}$. Lo **score matching** minimizza
la distanza attesa fra lo score del modello e quello dei dati,

$$
J(\theta) = \frac{1}{2}\,
\mathbb{E}_{\mathbf{x} \sim p_{\text{dati}}}
\left\lVert \nabla_{\mathbf{x}} \log p_\theta(\mathbf{x}) - \nabla_{\mathbf{x}} \log p_{\text{dati}}(\mathbf{x})
\right\rVert^2,
$$

che a prima vista è inutilizzabile, perché lo score dei dati non è noto, ma che
sotto certe ipotesi un'integrazione per parti trasforma in una quantità
calcolabile su un campione. L'integrazione per parti richiede regolarità:
$p_{\text{dati}}$ differenziabile, i due valori attesi
$\mathbb{E}\lVert\nabla_{\mathbf{x}}\log p_\theta\rVert^2$ e
$\mathbb{E}\lVert\nabla_{\mathbf{x}}\log p_{\text{dati}}\rVert^2$ finiti, e un
decadimento all'infinito ($p_{\text{dati}}(\mathbf{x})\, \nabla_{\mathbf{x}}
\log p_\theta(\mathbf{x}) \to 0$ per $\lVert\mathbf{x}\rVert \to \infty$,
condizione che annulla il termine di bordo). Per concludere che il minimo di
$J$ identifica il modello serve in più che la densità del modello sia
strettamente positiva ovunque, ipotesi che nel caso ben specificato si
trasmette ai dati {cite}`hyvarinen2005estimation`.

Proprio qui il metodo fallisce, per due motivi diversi. Il primo è che i dati
veri giacciono su una varietà di dimensione molto minore di quella dello
spazio che li contiene (l'insieme delle fotografie di volti non riempie
$\mathbb{R}^{D}$), e la positività ovunque viene meno. Il secondo è
che, quando il supporto si spezza in pezzi separati, lo score smette di
identificare la densità: due densità che differiscono per un fattore costante
diverso su ciascuna componente hanno lo stesso score.

Quindici anni dopo l'articolo del 2005, Li K. Wenliang e Heishiro Kanagawa
riprendono la seconda osservazione, che definiscono un fatto poco noto, e ne
misurano gli effetti sulle miscele {cite}`wenliang2020blindness`: è per questo
che tali metodi sbagliano i pesi delle componenti.

Se le ipotesi del teorema {cite}`hyvarinen2005estimation` valgono, si ottiene:

$$
J(\theta) = \mathbb{E}_{\mathbf{x} \sim p_{\text{dati}}}
\left[ \operatorname{tr}\!\big(\nabla_{\mathbf{x}}^2 \log p_\theta(\mathbf{x})\big)
+ \tfrac{1}{2} \left\lVert \nabla_{\mathbf{x}} \log p_\theta(\mathbf{x}) \right\rVert^2 \right]
+ \text{cost.},
$$

dove $\nabla_{\mathbf{x}}^2$ è la matrice hessiana rispetto a $\mathbf{x}$ e
la costante, che vale $\tfrac{1}{2}\mathbb{E}\lVert\nabla_{\mathbf{x}} \log
p_{\text{dati}}\rVert^2$, non dipende da $\theta$
{cite}`hyvarinen2005estimation`. La costante fa coincidere le due espressioni,
e la prima mostra perché $J$ è un obiettivo sensato: essendo una media di
norme al quadrato, $J \ge 0$, e $J = 0$ se e solo se i due score coincidono
quasi ovunque.

Nell'obiettivo non compaiono né $Z$ né catene di Markov, ma soltanto derivate
del modello. Il costo si è spostato sulla traccia dell'hessiana, e si può
quantificare: servono $D$ retropropagazioni per ogni esempio, dove $D$ è la
dimensione del dato, e su un'immagine il costo è proibitivo. Lo *sliced score
matching* lo evita proiettando gli score su direzioni casuali $\mathbf{v} \sim
\mathcal{N}(\mathbf{0}, \mathbf{I})$ prima di confrontarli. La traccia diventa
allora $\mathbb{E}_{\mathbf{v}}\big[\mathbf{v}^\top \nabla_{\mathbf{x}}^2 \log
p_\theta(\mathbf{x})\, \mathbf{v}\big]$, che richiede un solo prodotto
hessiana-vettore per proiezione, cioè due retropropagazioni invece di $D$
{cite}`song2020sliced`.

Nel 2011 Pascal Vincent dimostra che lo score matching su dati perturbati con
rumore gaussiano equivale, a meno di costanti, ad addestrare un *denoising
autoencoder* {cite}`vincent2011connection`. Sia $\tilde{\mathbf{x}} =
\mathbf{x} + \sigma \boldsymbol{\varepsilon}$, con $\boldsymbol{\varepsilon}
\sim \mathcal{N}(\mathbf{0}, \mathbf{I})$. Qui $\sigma$ è la deviazione
standard del rumore, e non la sigmoide della macchina di Boltzmann. Anche
$\boldsymbol{\varepsilon}$ va distinto dal passo $\epsilon$ della catena di
Langevin: è la stessa lettera greca, ma qui indica il rumore iniettato, che è
un vettore, ed è scritta in grassetto. Il bersaglio dello score sul dato
perturbato è allora noto in forma chiusa, $\nabla_{\tilde{\mathbf{x}}} \log
q_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = -(\tilde{\mathbf{x}} -
\mathbf{x})/\sigma^2 = -\boldsymbol{\varepsilon}/\sigma$, e l'obiettivo diventa
una regressione, cioè la predizione del rumore iniettato.

Resta da capire perché una regressione sullo score condizionato a $\mathbf{x}$
restituisca lo score della marginale $q_\sigma(\tilde{\mathbf{x}})$, che è
quello che serve per generare. Il collegamento è il teorema di Vincent, che si
basa su due osservazioni. La prima è l'identità

$$
\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}})
= \mathbb{E}_{\mathbf{x} \mid \tilde{\mathbf{x}}}\!\left[
\nabla_{\tilde{\mathbf{x}}} \log q_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\right],
$$

cioè lo score della marginale è la media del bersaglio condizionale sui dati
compatibili con $\tilde{\mathbf{x}}$. La seconda è che il minimo di una
regressione quadratica *è* la media condizionale del bersaglio. Minimizzando
la regressione si ottiene quindi esattamente lo score della marginale. È
questo il **denoising score matching**, che non richiede né l'hessiana né
MCMC.

A meno di una riponderazione per livello di rumore, è la loss dei modelli di
diffusione {cite}`song2021score`. La riponderazione è necessaria: senza di
essa il bersaglio $-\boldsymbol{\varepsilon}/\sigma$ farebbe esplodere il peso
dei livelli di rumore piccoli. Il fattore usato, proporzionale a $\sigma^2$, è
precisamente quello che cancella l’$1/\sigma$ e lascia la regressione sul
rumore nella sua forma più semplice.

Resta un limite: si impara lo score dei dati perturbati, non quello dei dati. Lo
score appreso è quello della densità marginale $q_\sigma$, ottenuta convolvendo
$p_{\text{dati}}$ con la gaussiana ($q_\sigma(\tilde{\mathbf{x}})$ e
$q_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ sono due oggetti diversi, come
sempre nella notazione delle densità). I due score coincidono solo nel limite
$\sigma \to 0$, e a $\sigma$ finito resta un errore sistematico che nessuna
quantità di dati riduce. È la ragione più immediata per cui i modelli di
diffusione usano una scala di livelli di rumore invece di uno solo, e il
campionamento li attraversa in successione.

`````

L'addestramento su dati perturbati di proposito collega due famiglie di modelli
che sembrano lontane. Il compito con cui si addestrano i modelli di diffusione,
«indovina il rumore che ho aggiunto a questa immagine», compare nel
{doc}`capitolo sulla diffusione </ModelliDiffusione/overview>` come una scelta
pratica e riuscita. Dal punto di vista dei modelli a energia è la soluzione di
un problema aperto dai tempi della macchina di Boltzmann: come dare forma a un
paesaggio senza mai calcolare la funzione di partizione. [Visti così, i
modelli di diffusione sono modelli a energia addestrati sulla
pendenza]{.pt-matita}.

Fra le due famiglie resta però una differenza tecnica. Un modello a energia
impara l'altezza del paesaggio, e da questa ricava la pendenza; un modello di
diffusione impara direttamente la pendenza, una freccia per ogni punto. E a
rigore niente garantisce che le frecce imparate siano la pendenza di
qualcosa: un campo di vettori è il gradiente di una funzione solo se il suo
rotore è nullo, e una rete che impara i vettori uno per uno non ha nessun
vincolo che lo imponga.

Per vedere che il caso può presentarsi davvero bastano quattro frecce disposte
lungo il bordo di un quadrato, in modo che ognuna punti alla successiva e il
giro si chiuda. Sembrano un pendio, ma chi le segue torna al punto di partenza
dopo essere sempre sceso, e un paesaggio in cui si scende sempre per tornare
dove si era non esiste. In compenso, rinunciare al vincolo rende l'addestramento
più stabile, e a chi genera immagini non è mai importato che il paesaggio esista
davvero.

## Terza via: cambiare la domanda, e chiederne una da sì o no

La terza via sposta il problema invece di risolverlo. Nel 2010 Michael Gutmann
e Aapo Hyvärinen osservano che stabilire quanto è probabile un dato è
difficile, mentre distinguere i dati veri da esempi generati artificialmente è
un problema di classificazione, e classificare si sa fare bene
{cite}`gutmann2010noise`. Il metodo si chiama **stima contrastiva col
rumore** (*noise-contrastive estimation*), e la sigla inglese con cui è noto
ovunque è **NCE**; il «rumore», qui, sono proprio gli esempi artificiali
generati per il confronto.

`````{tab} Elementare

Invece di chiedere al modello «quanto è probabile questa immagine?», gli si
chiede: «questa l'ho presa dal mondo o l'ho fabbricata io?». Si mescolano
esempi veri ed esempi finti, fabbricati da una sorgente di rumore di cui
sappiamo tutto, e si addestra il modello a smistarli. Per riuscirci il modello
deve sapere, almeno implicitamente, quanto ogni esempio è tipico dei dati: [la
conoscenza che serviva è tutta lì dentro, ma il modello l'ha acquisita
rispondendo a una domanda facile]{.pt-matita}.

Per smistare serve anche una soglia: quanto tipica deve essere un'immagine
perché il modello la dichiari vera. Quella soglia è la misura del continente, e
qui diventa un numero da imparare come tutti gli altri, corretto un poco alla
volta finché lo smistamento riesce.

Con la domanda sulle probabilità quel numero non si poteva lasciare libero: chi
rispondeva poteva dichiarare ogni cosa sempre più probabile, e per smentirlo
bisognava aver misurato la pioggia su tutto il continente. Quando invece deve
smistare, un modello che si comporta così si tradisce subito, perché a forza di
alzare le probabilità comincia a dichiarare veri anche gli esempi finti. E
quando lo smistamento riesce, quel numero coincide proprio con la misura del
continente, che nessuno ha mai fatta.

La riuscita del metodo, però, dipende dalla fabbrica degli esempi finti. Se la
fabbrica produce macchie grigie e gli esempi veri sono fotografie, smistarli è
banale, e il modello impara a riconoscere il grigio e nient'altro. E dove la
fabbrica non arriva mai non c'è confronto: lì il modello può dire qualunque
cosa.

Una delle due reti delle GAN usa lo stesso procedimento: è la rete che deve
dire se l'immagine che ha davanti viene dal mondo o se l'ha fabbricata l'altra
rete. Allo stesso modo si insegna a un computer ad assegnare dei numeri alle
parole di una lingua o ai nodi di un grafo: gli si mostrano accostamenti veri e
accostamenti inventati, e gli si chiede di distinguerli. Per le parole, quei
numeri sono i *word embedding* della {doc}`sezione su come si
rappresenta il testo </NaturalLanguageProcessing/rappresentare-testo>`; nella
{doc}`sezione sul mondo come grafo </GraphNeuralNetwork/dati-a-grafo>` il
procedimento ricompare con il suo nome inglese, *negative sampling*.

`````

`````{tab} Superiore

La noise-contrastive estimation (NCE) affianca ai dati un rumore di
riferimento $p_n$, noto e campionabile, e addestra un classificatore logistico
a distinguere le due sorgenti. Il rumore deve essere strettamente positivo
ovunque lo siano i dati, e la richiesta è essenziale: dove non arrivano
campioni di rumore la densità dei dati non è identificabile, e il lavoro del
2010 la enuncia come condizione del teorema, non come consiglio. Quel lavoro
tratta il caso con tanti campioni di rumore quanti dati ($\nu = 1$)
{cite}`gutmann2010noise`. Nella formulazione generale, che gli stessi autori
danno due anni dopo sul *Journal of Machine Learning Research*
{cite}`gutmann2012noise`, con $\nu$ campioni di rumore per ogni dato le due
sorgenti si mescolano in proporzione $\tfrac{1}{1+\nu}$ e $\tfrac{\nu}{1+\nu}$.
Applicando la formula di Bayes con queste due probabilità a priori, la
probabilità a posteriori che $\mathbf{x}$ venga dai dati è

$$
P(\text{dati} \mid \mathbf{x})
= \frac{p_\theta(\mathbf{x})}{p_\theta(\mathbf{x}) + \nu\, p_n(\mathbf{x})}
= \sigma\!\left(\log p_\theta(\mathbf{x}) - \log p_n(\mathbf{x}) - \log \nu\right),
$$

dove $\sigma$ è di nuovo la sigmoide, e non la deviazione standard del rumore
incontrata poco fa. Si massimizza la log-verosimiglianza di questa
classificazione binaria,

$$
J(\theta) = \mathbb{E}_{\mathbf{x} \sim p_{\text{dati}}}\big[\log h_\theta(\mathbf{x})\big]
+ \nu\, \mathbb{E}_{\mathbf{x} \sim p_n}\big[\log\big(1 - h_\theta(\mathbf{x})\big)\big],
$$

con $h_\theta(\mathbf{x}) = P(\text{dati} \mid \mathbf{x})$ definita come
sopra. Se $p_n$ è positiva dove lo è $p_{\text{dati}}$ e il modello contiene la
distribuzione vera, lo stimatore è consistente per ogni $\nu$. Per $\nu \to
\infty$, inoltre, la sua varianza asintotica smette di dipendere dal rumore e,
se il modello è già normalizzato, raggiunge quella della massima
verosimiglianza. A $\nu$ fissato gli autori consigliano un rumore che somigli
ai dati almeno sotto qualche aspetto, ad esempio nella covarianza, perché con
un rumore troppo diverso la classificazione è facile e insegna poco
{cite}`gutmann2012noise`.

NCE tratta $\log Z$ come un parametro in più, stimato insieme agli altri: il
modello non normalizzato $\log p_\theta(\mathbf{x}) = -E_\theta(\mathbf{x}) -
c$ impara anche $c$, perché al classificatore la costante *serve* per
calibrarsi. Con la massima verosimiglianza questo è impossibile, e non
soltanto inutile: lasciando $c$ libero, la verosimiglianza si può far crescere
quanto si vuole mandando $c \to -\infty$, cioè dichiarando una densità sempre
più alta in ogni punto, e il problema non ha soluzione. Lì è il vincolo
di normalizzazione a impedirlo, e NCE vi rinuncia
{cite}`gutmann2010noise`.

Rinunciare al vincolo, però, non significa perdere la normalizzazione:
all'ottimo la costante appresa coincide con il logaritmo della funzione di
partizione, $\hat c = \log Z(\hat\theta)$, perché il massimo della funzione
obiettivo, preso su tutte le densità non normalizzate, ha integrale uno senza
che lo si imponga (Teorema 1 in {cite}`gutmann2012noise`). [NCE normalizza il
modello senza mai sommare su tutto lo spazio, ed è l'unica delle tre vie a
restituire una densità]{.pt-matita}.

La InfoNCE dei metodi contrastivi applica la stessa idea con molti campioni di
rumore per ogni dato e una softmax al posto della sigmoide, e la si ritrova
nella sezione {doc}`Perché non collassa, e come si fa a saperlo
</AutoSupervisione/collasso-e-misura>`.

Il discriminatore delle GAN è affine a NCE: entrambi imparano a stimare il
rapporto fra due densità. NCE, però, conosce la densità del rumore, e dal
rapporto ricava quella dei dati; la GAN non conosce quella del generatore, e si
ferma al rapporto. Il *negative sampling* di word2vec
{cite}`mikolov2013distributed` è invece una semplificazione dichiarata, che
rinuncia alla garanzia: conserva i campioni di rumore ma ne scarta le
probabilità, cioè il termine che rendeva la stima un rapporto, e gli autori
scrivono che per il loro scopo quella proprietà non serve. Il *negative
sampling* compare nel secondo dei due articoli su word2vec, mentre il primo
usava la softmax gerarchica.

`````

## Le tre strade a confronto

La {numref}`tab-tre-vie` mette a confronto le tre vie.

```{list-table} Tre modi di evitare la misura del continente, e il costo di ciascuno.
:header-rows: 1
:name: tab-tre-vie
:widths: 22 34 44

* - Via
  - Che cosa fa con la misura del continente ($Z$)
  - Che cosa costa
* - **Campionamento** (Langevin e parenti)
  - Non la calcola mai, la sostituisce: all'addestramento serve una media sulle
    risposte che il modello si immagina, non quel numero, e per produrle basta
    la pendenza sotto i piedi
  - Tempo. Le palline restano intrappolate da una parte quando le montagne
    sono alte, e in alta dimensione lo sono; e da dentro non si vede
* - **Score matching**, cioè imparare la pendenza (e la sua forma *denoising*,
    su dati sporcati apposta)
  - La elimina, perché sparisce nel passaggio dall'altezza alla pendenza
  - Nella forma originale un conto su come la pendenza stessa cambia da un
    punto al vicino (in gergo, le derivate seconde), caro
    in alta dimensione; nella forma *denoising*, il fatto che la pendenza
    imparata è quella dei dati sporcati di rumore, non dei dati
* - **NCE** (*noise-contrastive estimation*, la domanda sì o no) e parenti
  - La tratta come un parametro in più, da imparare insieme agli altri; e alla
    fine la ritrova giusta, senza averla mai calcolata
  - Dipende dal rumore che si sceglie: la stima resta corretta con
    qualunque rumore che copra i dati, ma se è troppo diverso distinguere
    diventa facile e servono moltissimi esempi per imparare poco
```

[Nessuna delle tre vie è priva di costi]{.pt-matita}. Hanno tutte lo stesso
scopo, costruire un modello della forma del paesaggio, e si distinguono per il
tipo di costo che accettano.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Su un paesaggio disegnato senza vincoli, misurare l'intero continente è
  impossibile, prima ancora che costoso. Cento neuroni, cioè cento
  interruttori accesi o spenti, hanno un numero di configurazioni di trentuno
  cifre: a un miliardo di configurazioni al secondo, per percorrerle tutte
  servirebbero quasi tremila volte l'età dell'universo. Eppure cento
  interruttori bastano appena per un'immagine in bianco e nero di dieci pixel
  per dieci.
- Imparare vuol dire abbassare il paesaggio dove stanno i dati veri e alzarlo
  dove il modello immagina cose che non esistono. Il primo intervento è
  facile, perché i dati veri li abbiamo già; il secondo no, perché per sapere
  che cosa il modello immagina bisogna prima fargli produrre qualcosa.
- Prima via, campionare. La pallina su un tavolo che vibra scende, ma ogni
  tanto risale e cambia valle, e alla lunga passa più tempo in basso che in
  cima. Le basta la pendenza sotto i piedi, e non ha mai bisogno della misura
  del continente. Nell'esempio a due valli ricostruisce le proporzioni giuste
  entro pochi millesimi; il limite è il tempo, perché le montagne alte la
  tengono prigioniera da una parte sola.
- Seconda via, la pendenza. Invece di dire quanta pioggia spetta a ogni punto,
  si dice da che parte si scende e con quale pendenza: è una descrizione tutta
  locale, che basta a ricostruire la forma del paesaggio, ma non le
  proporzioni fra regioni lontane e separate. Se la si impara su dati sporcati
  di proposito, diventa il compito «indovina il rumore che ti ho aggiunto»,
  cioè quello che imparano i modelli di diffusione.
- Terza via, la domanda sì o no. Al posto di «quanto è probabile questo?» si
  chiede «viene dal mondo o l'ho fabbricato io?», e si addestra il modello a
  distinguere gli esempi veri da quelli finti. Il metodo funziona, ma dipende
  dal rumore con cui si fabbricano i finti: se è troppo diverso dai dati,
  smistare diventa facile, e per imparare qualcosa servono moltissimi esempi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Per un'energia senza vincoli sull'architettura, $Z$ è fuori portata prima
  ancora che costosa. Con $N = 100$ variabili binarie gli stati sono $\approx
  1{,}27 \times 10^{30}$, e a un miliardo di stati al secondo enumerarli
  richiederebbe quasi tremila volte l'età dell'universo.
- Il gradiente della log-verosimiglianza si compone di una fase positiva, che
  abbassa l'energia sui dati, e di una fase negativa, che la rialza sui
  campioni del modello; è la seconda a richiedere di saper campionare da
  $p_\theta$.
- Langevin:
  $\mathbf{x}_{k+1} = \mathbf{x}_k - \frac{\epsilon}{2}\nabla_{\mathbf{x}} E_\theta(\mathbf{x}_k) + \sqrt{\epsilon}\, \mathbf{z}_k$.
  Usa solo $\nabla_{\mathbf{x}} E$, mai $Z$: nell'esempio a doppia buca
  ricostruisce la distribuzione esatta entro pochi millesimi, con un errore
  sistematico proporzionale a $\epsilon$. Il prezzo è il tempo: gli
  scavalcamenti di una barriera calano come $e^{-\Delta E}$ (Kramers).
- Lo score matching {cite}`hyvarinen2005estimation` confronta i gradienti
  invece delle densità; la sua forma denoising {cite}`vincent2011connection`
  trasforma il problema in una regressione sul rumore, ed è la loss dei
  modelli di diffusione.
- NCE {cite}`gutmann2010noise` trasforma la stima di densità in una
  classificazione dati contro rumore, con $\log Z$ trattato come un parametro
  che all'ottimo coincide con il valore vero {cite}`gutmann2012noise`. Il
  *negative sampling* di word2vec ne discende.
```
`````

Resta una quarta possibilità, che cambia lo scopo invece del metodo: rinunciare
del tutto a chiedere la probabilità. Se ciò che si vuole è decidere, ordinare o
pianificare, e non stampare percentuali, un modello della distribuzione è
superfluo: basta l'energia, e la funzione di partizione non va nemmeno
calcolata. È la tesi della {doc}`cornice di LeCun
</ModelliEnergia/energia-come-compatibilita>`, che interpreta l'energia come
un giudizio di compatibilità fra due cose.