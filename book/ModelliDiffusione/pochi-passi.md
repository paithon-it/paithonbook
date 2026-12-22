---
titolo_ricerca: "Consistency models: generare in pochi passi"
descrizione: "Come passare da mille passi a uno solo: distillazione, consistency
  model e condizione di consistenza, e che cosa si perde in qualità."
---
# Da mille passi a uno: insegnare a saltare

Un maestro di scacchi calcola dieci mosse in avanti, un principiante ne
calcola due: giocano allo stesso gioco, ma con uno sforzo molto diverso. Se
però il maestro gioca un migliaio di partite e il principiante le studia
tutte, il principiante può imparare a riconoscere le posizioni e a fare la
mossa giusta senza calcolare niente: al ragionamento ha sostituito il ricordo
della conclusione a cui il ragionamento portava.

Con i modelli di diffusione si procede allo stesso modo: [un modello che
integra la traiettoria in molti passi, il maestro, insegna a un secondo
modello, lo studente, a ottenere lo stesso risultato in pochi passi o in uno
solo]{.pt-matita}. Il procedimento si chiama distillazione, come nella
{doc}`sezione sul modello piccolo che imita
</Efficienza/un-modello-piccolo-che-imita>`, con una differenza: là a ridursi
era la rete, mentre qui la rete conserva la sua dimensione e a ridursi è il
numero di passi.

La strada è diversa anche da quella della {doc}`sezione sui campionatori
veloci </ModelliDiffusione/campionatori-veloci>`, che percorre meglio la stessa
traiettoria. Qui cambia invece l'oggetto che la rete impara, e lo cambiano
tutti i metodi descritti di seguito, anche quelli che non hanno un maestro da
imitare: grazie a loro oggi un'immagine può uscire da una sola valutazione
della rete.

## Insegnare a fare in un passo quello che il maestro fa in due

`````{tab} Elementare

Il metodo più diretto, la **distillazione progressiva** (*progressive
distillation*), è anche il primo che ha funzionato. Si prende il modello che
sa generare in mille passi e, in un punto qualsiasi del percorso, gli si fanno
compiere due passi consecutivi; poi si addestra un secondo modello ad arrivare
nello stesso punto con un passo solo.
Quando ha imparato a farlo su tutti i tratti del percorso, il secondo modello
svolge in cinquecento passi il lavoro che il primo svolgeva in mille.

Poi il procedimento si ripete: il secondo modello diventa il maestro, un terzo
modello impara a dimezzarne ancora i passi, e si scende a duecentocinquanta.
[Ogni giro dimezza i passi, quindi dieci giri portano da mille passi a
uno]{.pt-matita}. Il calcolo è quello del foglio piegato più volte a metà,
letto al contrario: ogni piegatura raddoppia gli strati, e dieci piegature ne
fanno più di mille.

Ogni giro è un addestramento a sé, e i giri non diventano più brevi (gli
ultimi due, anzi, durano il doppio). Il costo complessivo resta però contenuto,
per due ragioni. La prima è che per ogni esempio il maestro va interrogato
soltanto due volte, per quanti passi sappia fare; la seconda è che per passare
da mille passi a uno bastano una decina di giri. Salimans e Ho, che hanno
proposto il metodo, rilevano infatti che il costo per arrivare a quattro passi
non supera quello dell'addestramento del modello di partenza. Il metodo
trasforma tempo di generazione in tempo di addestramento, in una proporzione
favorevole, e per questo si è diffuso.

Quando i passi si riducono a pochi e lunghi, diventa decisiva anche la domanda
a cui la rete è addestrata a rispondere. Se le si chiede «qual era il
disturbo?», l'immagine va ancora ricavata dalla risposta. All'inizio del
ritorno questo passaggio è disastroso, perché lì dell'immagine non resta quasi
niente: per ricavarla bisogna dividere per quel quasi niente, e ogni errore
sul disturbo viene moltiplicato. All'altro estremo succede il
contrario: del disturbo non resta quasi niente, e se la rete risponde alla
domanda «com'era l'immagine pulita?», per ricavare il disturbo bisogna dividere
di nuovo per quel quasi niente.

Un modello che fa passi lunghi attraversa i due estremi in un colpo solo, e
gli serve quindi una domanda che resti affidabile in entrambi. Questa domanda
è la velocità, la quarta della {doc}`sezione sul limite continuo
</ModelliDiffusione/sde-e-ode>`, che combina disturbo e immagine pulita: è
nata proprio per questo scopo, insieme alla distillazione progressiva.

`````

`````{tab} Superiore

La **distillazione progressiva** (*progressive distillation*)
{cite}`salimans2022progressive` addestra uno studente
$\boldsymbol{\epsilon}_\phi$ a riprodurre in un solo passo il risultato di due
passi del maestro $\boldsymbol{\epsilon}_\theta$. Indicato con
$\Psi^{(2)}_{t\to t''}$ il risultato di due passi DDIM del maestro da $t$ a
$t''$, passando per $t'$, il bersaglio dello studente è

$$
\mathbf{x}_{t''}^{\text{obiettivo}} = \Psi^{(2)}_{t\to t''}(\mathbf{x}_t),
\qquad
\mathcal{L}(\phi) = \mathbb{E}\Big[w(t)\big\lVert
\Psi^{(1)}_{t\to t''}(\mathbf{x}_t;\phi)
- \mathbf{x}_{t''}^{\text{obiettivo}}\big\rVert^2\Big] .
$$

Il peso $w(t)$ dipende dalla forma in cui si scrive la perdita. Salimans e Ho
la scrivono nello spazio del dato, $w(\lambda_t)\lVert\tilde{\mathbf{x}} -
\hat{\mathbf{x}}_\phi(\mathbf{x}_t)\rVert^2$, e scelgono il bersaglio
$\tilde{\mathbf{x}}$ in modo che un passo DDIM dello studente da $\mathbf{x}_t$
arrivi in $\Psi^{(2)}_{t\to t''}(\mathbf{x}_t)$. Scrivere la perdita sul punto
di arrivo, come nella formula iniziale, equivale a moltiplicarla per
$(\alpha_{t''} - \sigma_{t''}\alpha_t/\sigma_t)^2$.

Per il peso nello spazio del dato confrontano lo SNR troncato,
$\max(\alpha_t^2/\sigma_t^2, 1)$, e lo SNR più uno, $1 + \alpha_t^2/\sigma_t^2$,
che è il peso implicito nella $\mathbf{v}$-prediction. Nei loro esperimenti
tutte le combinazioni proposte funzionano, tranne la predizione di
$\boldsymbol{\epsilon}$ pesata con lo SNR troncato, che diverge.

Al termine di un'iterazione lo studente diventa il nuovo maestro, e il
procedimento si ripete: [$K$ iterazioni riducono il numero di passi di un
fattore $2^K$, quindi dieci iterazioni portano da $1024$ passi a
$1$]{.pt-matita}.

La scelta della parametrizzazione è decisiva. Con passi lunghi, infatti, a $t$
grande l'immagine ricavata dal rumore predetto ha varianza esplosiva:
lì $\alpha_t\to 0$, e ricostruire $\hat{\mathbf{x}}_0 =
(\mathbf{x}_t-\sigma_t\hat{\boldsymbol{\epsilon}})/\alpha_t$ amplifica ogni
errore di $\hat{\boldsymbol{\epsilon}}$ di un fattore $1/\alpha_t$. All'estremo
opposto succede il contrario: lì tende a zero il coefficiente del rumore, e
degenera il rumore ricavato dall'immagine predetta. La
$\mathbf{v}$-prediction, $\hat{\mathbf{v}} =
\alpha_t \boldsymbol{\epsilon}-\sigma_t\mathbf{x}_0$, nasce in questo stesso
articolo e per questa ragione: resta ben condizionata a entrambi gli estremi,
dove le altre parametrizzazioni degenerano. Gli autori osservano che nella
distillazione funziona anche la predizione diretta di $\mathbf{x}_0$; quella
che si è imposta, tuttavia, è la $\mathbf{v}$.

Conta anche lo schedule del rumore. Se all'ultimo passo $\alpha_T$ non è zero,
in addestramento il modello a un passo riceve un ingresso che contiene ancora
un residuo di segnale, mentre in generazione quel residuo non c'è. La
discrepanza fra addestramento e uso esiste con qualunque numero di passi, ma
con un passo solo l'intera immagine dipende da quel primo ingresso. Salimans e
Ho distillano quindi con uno schedule a SNR terminale nullo, e lo trovano
leggermente migliore di uno schedule che parte da uno SNR non nullo.

Il limite del metodo è strutturale: lo studente insegue le traiettorie del
maestro, quindi ne eredita gli errori, e nulla lo spinge a superarlo. La
qualità del maestro fa dunque da limite superiore, e ogni iterazione se ne
allontana un poco, perché ogni nuovo studente aggiunge il proprio errore di
approssimazione a quello ereditato. Il peggioramento resta piccolo finché i
passi sono qualche unità, e diventa netto quando si scende a due e a uno.

`````

## Far combaciare le distribuzioni invece delle traiettorie

`````{tab} Elementare

Inseguire le traiettorie ha un difetto. Se per imparare a disegnare copi i
tratti di un maestro, uno per uno e nell'ordine in cui li traccia, quando il
maestro sbaglia un tratto tu copi anche l'errore, e non puoi diventare più
bravo di lui. A chi ha commissionato il disegno, però, interessa il disegno
finito, non la sequenza dei tratti: se gli consegni un disegno altrettanto
bello, fatto per un'altra strada, va bene lo stesso, e magari è persino
migliore.

Da questa osservazione nasce la seconda famiglia di metodi. Allo studente non
si chiede più di ripercorrere il cammino del maestro, ma di produrre immagini
distribuite come quelle del maestro: prese tutte insieme, devono mostrare gli
stessi tipi di immagine nelle stesse proporzioni. La richiesta è più debole,
perché nessuna immagine deve coincidere con una del maestro: conta soltanto
l'insieme. Ha una conseguenza notevole: [uno studente così può risultare
migliore del maestro, perché non è obbligato a riprodurne gli
errori]{.pt-matita}.

Resta il problema tecnico: come si misura se due insiemi di immagini sono
distribuiti allo stesso modo. Le risposte sono due. La prima affida il
confronto a un giudice che impara a distinguere le immagini vere da quelle
dello studente: è l'idea delle {doc}`reti avversarie </GAN/overview>`.

La seconda risposta, più stabile, confronta le due distribuzioni attraverso il
loro punteggio, cioè il verso della salita: la direzione che in ogni punto
indica da che parte le immagini si fanno più credibili. Servono due modelli:
il primo conosce il verso della salita dei dati veri, ed è il maestro stesso;
il secondo impara quello delle immagini dello studente. Lo studente viene poi
corretto finché i due non indicano ovunque la stessa direzione. Questa
correzione, però, non tratta allo stesso modo i due errori possibili: punisce
lo studente quando disegna dove il maestro non disegnerebbe mai, molto più di
quando dimentica un tipo di immagine che il maestro sa fare.

Spesso le due risposte si usano insieme, e allora il giudice serve a
confrontare lo studente anche con le immagini vere, e non soltanto con il
maestro.

`````

`````{tab} Superiore

La **distillazione per corrispondenza di distribuzione** sostituisce l'errore
sulle traiettorie con una divergenza fra la distribuzione $p_\phi$ dello
studente e la distribuzione $p_\theta$ del maestro. La formulazione più usata,
la *distribution matching distillation* (DMD) di Yin e colleghi
{cite}`yin2024one`, minimizza la KL inversa fra le due distribuzioni diffuse
allo stesso livello di rumore $t$, mediata su $t$. Si lavora sulle versioni
diffuse perché sui dati puliti i due punteggi non si saprebbero stimare,
mentre su quelle diffuse sì. La divergenza è

$$
D_{\mathrm{KL}}\big(p_\phi \,\|\, p_\theta\big),
$$

il cui gradiente rispetto ai parametri dello studente dipende dalle due
distribuzioni solo attraverso i loro punteggi:

$$
\nabla_\phi D_{\mathrm{KL}}
= -\,\mathbb{E}\Big[\big(\nabla\log p_\theta(\mathbf{x})
- \nabla\log p_\phi(\mathbf{x})\big)^\top
\frac{\partial \mathbf{x}}{\partial \phi}\Big] .
$$

Il primo punteggio è fornito dal maestro; il secondo si stima con un modello di
diffusione ausiliario, addestrato in linea sui campioni dello studente. Il
gradiente si annulla quando i due punteggi coincidono, cioè quando le due
distribuzioni sono uguali. Conta anche il verso della KL: quella inversa
penalizza lo studente che mette massa dove il maestro non ne ha, e lascia quasi
impunito quello che ignora qualche moda del maestro. Questo comportamento si
dice *mode-seeking*, e spiega perché questi metodi concentrano la
distribuzione, con qualità alta e copertura più bassa.

In DMD la stabilità viene da una perdita di regressione su coppie
rumore-immagine generate in anticipo dal maestro, che tengono lo studente
legato alle traiettorie da cui provengono. Per CIFAR-10 generare le coppie
richiede meno dell'uno per cento del calcolo di addestramento; per Stable
Diffusion 1.5 servono mezzo milione di coppie con peso di guida 3 e dodici
milioni con peso 8.

DMD2 {cite}`yin2024improved` elimina la regressione e rimedia all'instabilità
che ne deriva aggiornando il modello del punteggio dello studente più spesso
del generatore (*two time-scale update rule*). Aggiunge poi una perdita
avversaria, con un discriminatore che confronta i campioni dello studente con
immagini vere, in modo che lo studente impari anche dai dati e non soltanto
dal punteggio, imperfetto, del maestro. Il risultato è uno studente a un passo
con FID $1{,}28$ su ImageNet $64\times64$, che supera il maestro.

L’*adversarial diffusion distillation* di Sauer e colleghi
{cite}`sauer2024adversarial` fa del discriminatore la componente principale.
Lo studente, inizializzato con i pesi del maestro, è giudicato da un
discriminatore che lavora sulle caratteristiche di una rete visiva
preaddestrata e congelata; una perdita di distillazione del punteggio lo tiene
vicino al maestro. Il modello ottenuto genera in un numero di passi compreso
fra uno e quattro.

La differenza sostanziale rispetto alla distillazione progressiva è che [il
vincolo riguarda la distribuzione, non la traiettoria]{.pt-matita}. Ne segue
che lo studente può superare il maestro; nella distillazione progressiva la
perdita non lo favorisce, perché lì il bersaglio è l'uscita del maestro. Lo si
è anche osservato: modelli a uno o due passi superano il maestro a molti passi
su metriche percettive, pur coprendo meno mode del maestro. Lo
svantaggio è un addestramento con tre reti in gioco, con i problemi di
stabilità che ne derivano.

`````

## La condizione di consistenza

`````{tab} Elementare

Il salto si può ottenere anche senza un maestro da imitare, a partire da
un'osservazione così semplice da sembrare inutile, finché non la si esamina
con attenzione.

Prendi una traiettoria, quella che porta da un certo rumore a una certa
immagine, e mettiti in un suo punto qualsiasi: a metà, a un quarto, dove vuoi.
La domanda «dove va a finire questo percorso?» ha sempre la stessa risposta,
perché il percorso è uno solo: da punti diversi, e in istanti diversi, la
destinazione resta la stessa.

Sembra un'ovvietà, ma diventa una richiesta fortissima quando la si impone a
una funzione da imparare. A una rete si chiede di rispondere alla domanda
«dove si va a finire da qui?», e si pretende che dia la stessa risposta in
tutti i punti di una stessa traiettoria. Una rete che soddisfa questa
richiesta è, per definizione, un generatore a un passo: le si dà un rumore
qualsiasi, e risponde direttamente con l'immagine. Una rete di questo tipo si
chiama **consistency model**, cioè modello di consistenza.

Questa richiesta si può imporre anche senza conoscere la risposta giusta.
Basta prendere due punti vicini della stessa traiettoria e chiedere che la
rete dia la stessa risposta in entrambi; ripetuto su molte coppie, il vincolo
lega fra loro le risposte lungo tutta la traiettoria. La coppia di punti
vicini si può ottenere anche con un passo di un maestro, ma in quel caso la
rete non può risultare più precisa di quel passo.

Resta un pericolo: rispondere sempre la stessa cosa, ovunque, soddisferebbe la
richiesta e sarebbe una risposta inutile. L'ancora che lo impedisce [è il
punto di arrivo, dove la risposta giusta si conosce]{.pt-matita}: a rumore
zero, l'immagine è quella che si sta guardando.

`````

`````{tab} Superiore

Sia $\{\mathbf{x}_t\}$ la soluzione della PF-ODE. Cerchiamo una funzione
$\mathbf{f}_\phi(\mathbf{x},t)$ che soddisfi la **condizione di
autoconsistenza** (*self-consistency*)

$$
\mathbf{f}_\phi(\mathbf{x}_t,t) = \mathbf{f}_\phi(\mathbf{x}_s,s)
\quad\text{per ogni } s,t \text{ sulla stessa traiettoria},
$$

con la condizione al contorno
$\mathbf{f}_\phi(\mathbf{x},\varepsilon) = \mathbf{x}$, dove $\varepsilon$ è un
istante piccolo e fissato, in cui la traiettoria si arresta invece di arrivare
a zero (e che non ha niente a che vedere con il rumore
$\boldsymbol{\epsilon}$). La condizione al contorno si impone per costruzione,
con una parametrizzazione del tipo

$$
\mathbf{f}_\phi(\mathbf{x},t)
= c_{\text{skip}}(t)\,\mathbf{x} + c_{\text{out}}(t)\,F_\phi(\mathbf{x},t),
\qquad
c_{\text{skip}}(\varepsilon)=1,\; c_{\text{out}}(\varepsilon)=0 .
$$

[Senza la condizione al contorno anche una funzione costante soddisferebbe la
consistenza, e sarebbe una soluzione degenere]{.pt-matita}.

Le funzioni così costruite sono i **consistency model**
{cite}`song2023consistency`, che si addestrano in due modi. La **distillazione
di consistenza** (*consistency distillation*) usa un maestro per compiere il
passo $t\to s$ (il punto raggiunto è $\hat{\mathbf{x}}_s$) e impone
$\mathbf{f}_\phi(\mathbf{x}_t,t)\approx
\mathbf{f}_{\phi^-}(\hat{\mathbf{x}}_s,s)$, minimizzando
$\mathbb{E}\big[w(t)\,d\big(\mathbf{f}_\phi(\mathbf{x}_t,t),\mathbf{f}_{\phi^-}(\hat{\mathbf{x}}_s,s)\big)\big]$
con $d$ una distanza (nel lavoro originale la migliore è LPIPS). Qui $\phi^-$
indica una copia a media mobile dei parametri, che fa da bersaglio e stabilizza
sensibilmente l'addestramento. La ragione è la stessa della rete-target del
{doc}`Deep Q-Network </DeepReinforcementLearning/dqn>`: la stima non deve
inseguire un bersaglio che si muove insieme a lei. Nel Deep Q-Network, però, la
copia si aggiorna periodicamente invece che con una media mobile.

Supponiamo che la perdita sia nulla (con $\phi^-=\phi$), che $\mathbf{f}_\phi$
sia lipschitziana in $\mathbf{x}$ e che il solutore del maestro abbia errore
locale $O(\Delta t^{p+1})$, dove $\Delta t$ è il passo massimo della griglia di
tempi. Il teorema 1 di Song e colleghi afferma che allora la funzione appresa
dista dalla mappa esatta $O(\Delta t^{p})$: la garanzia è quella del solutore
del maestro, e non di più.

L’**addestramento di consistenza** (*consistency training*) fa invece a meno
del maestro: sostituisce il suo passo con uno stimatore non distorto del
punteggio, ricavato dal rumore iniettato, e addestra la rete da zero. In
questo regime la copia a media mobile si è poi rivelata d'intralcio. Nella
versione migliorata di Song e Dhariwal {cite}`song2024improved` il bersaglio è
la rete stessa con il gradiente fermato. La stessa versione adotta una perdita
di Pseudo-Huber e uno schedule del rumore lognormale, e con queste modifiche
l'addestramento da zero supera la distillazione a uno e a due passi.

Il campionamento a un passo è $\mathbf{x}_\varepsilon =
\mathbf{f}_\phi(\mathbf{x}_T,T)$. Quello a pochi passi alterna salti e
reiniezioni di rumore: si salta a $\hat{\mathbf{x}}_0$, si somma al risultato
rumore campionato fino a riportarlo a un livello di rumore intermedio $\tau_k$,
e si salta di nuovo. I livelli intermedi formano una sequenza decrescente
fissata in partenza. Due o quattro iterazioni di questo tipo recuperano gran
parte del divario con il maestro, ed è così che questi modelli si usano in
pratica.

`````

## Il quadro che tiene insieme tutto: imparare la mappa, non la velocità

`````{tab} Elementare

La distillazione progressiva e i consistency model sembrano tecniche diverse,
ma visti da una certa distanza sono lo stesso procedimento. La famiglia che fa
combaciare le distribuzioni resta fuori da questo quadro per sua natura: il
suo studente non impara dove porta la strada del maestro, ma una strada
qualsiasi, purché le destinazioni, prese tutte insieme, si distribuiscano come
quelle del maestro.

Un modello di diffusione ordinario impara la velocità istantanea: dove andare
adesso, per un tratto piccolissimo. Per sapere dove si arriva bisogna sommare
molti di questi tratti, uno dopo l'altro, cioè fare molti passi (in
matematica questa somma si chiama integrale). La distillazione progressiva e i
consistency model imparano invece qualcosa che contiene già la somma fatta: la
destinazione, oppure la velocità media su un tratto lungo.

La velocità media spiega da dove viene il guadagno. In un viaggio da Milano a
Roma la velocità istantanea cambia di continuo, e per sapere dove si arriva
bisogna seguirla minuto per minuto; se invece qualcuno ti dice la velocità
media dell'intero viaggio, calcoli la destinazione con una moltiplicazione.
[Basta un passo solo, e il risultato è esatto invece che
approssimato]{.pt-matita}, perché la velocità media è definita proprio così.

Da questa idea nasce la famiglia più generale, che invece di una sola
destinazione impara la mappa fra due istanti qualsiasi: dove si arriva se si
parte da un certo punto a una certa ora e si viaggia fino a un'altra ora. Chi
impara questa mappa può fare un passo solo, due o venti, con lo stesso
modello, e decidere di volta in volta quanto calcolo dedicare a un'immagine. I
metodi che negli articoli portano nomi diversi sono casi particolari di questa
mappa: c'è chi impara la sola destinazione finale, chi il tratto lungo, chi
quello corto.

`````

`````{tab} Superiore

Il quadro unificante è quello delle **mappe di flusso** (*flow maps*)
{cite}`boffi2025flow`. Un modello di diffusione ordinario apprende il campo di
velocità istantaneo $\mathbf{u}_t(\mathbf{x})$, e per generare occorre
integrarlo. I metodi a pochi passi apprendono invece direttamente l'operatore
di soluzione

$$
\Phi_{t\to s}(\mathbf{x}) := \mathbf{x} + \int_t^s
\mathbf{u}_r(\mathbf{x}_r)\,\mathrm{d}r ,
$$

o una sua restrizione. Le famiglie si collocano così:

| metodo | che cosa apprende |
|---|---|
| diffusione, flow matching | $\mathbf{u}_t$, la velocità istantanea |
| consistency model | $\Phi_{t\to 0}$, la sola destinazione |
| consistency trajectory model | $\Phi_{t\to s}$ per $s$ qualsiasi |
| mean flow | $\bar{\mathbf{u}}(\mathbf{x},t,s) := \frac{1}{s-t}\int_t^s \mathbf{u}_r\,\mathrm{d}r$ |

Il mean flow rende evidente perché un passo basti. Per definizione vale
$\Phi_{t\to s}(\mathbf{x}) = \mathbf{x} + (s-t)\,\bar{\mathbf{u}}$, quindi [un
singolo passo di Eulero con la velocità media è esatto]{.pt-matita}, mentre lo
stesso passo con la velocità istantanea ha errore $O((s-t)^2)$. Tutto il
guadagno sta in questa sostituzione, e tutto il costo nel fatto che
$\bar{\mathbf{u}}$ dipende da due tempi invece che da uno: la rete ha un
ingresso in più, e il problema di approssimazione è più difficile. Il
consistency trajectory model è di Kim e colleghi
{cite}`kim2024consistency`; il mean flow è di Geng e colleghi
{cite}`geng2025mean`, del 2025, e il suo ruolo nella pratica è ancora da
stabilire.

In tempo continuo la consistenza si scrive come una condizione differenziale
sulla mappa,
$\frac{\mathrm{d}}{\mathrm{d}t}\Phi_{t\to s}(\mathbf{x}_t)=\mathbf{0}$ lungo
la traiettoria. Sviluppando la derivata si ottiene
$\partial_t\Phi + (\nabla_{\mathbf{x}}\Phi)\,\mathbf{u}_t = \mathbf{0}$, in cui
compare un prodotto Jacobiano-vettore: si calcola con la differenziazione
automatica in avanti, al costo di una passata in più. In questa forma i metodi
più recenti si addestrano senza discretizzare il tempo
{cite}`lai2026principles`.

`````

Le due identità su cui poggiano i generatori a un passo sono la consistenza
(fermarsi a metà strada e ripartire porta nello stesso punto) e l'esattezza
del passo singolo con la velocità media. Si controllano in dieci righe di
codice, sullo stesso banco di prova dei campionatori veloci.

```python
import numpy as np

MODI = np.array([-1.5, 1.5])
T_MIN = 1e-3
B_MIN, B_MAX = 0.1, 20.0
beta = lambda t: B_MIN + t * (B_MAX - B_MIN)
alpha = lambda t: np.exp(-0.5 * (B_MIN * t + 0.5 * (B_MAX - B_MIN) * t**2))
sigma = lambda t: np.sqrt(1 - alpha(t)**2)

def eps(x, t):
    a, s = alpha(t), sigma(t)
    d = x[:, None] - a * MODI[None, :]
    w = np.exp(-0.5 * (d / s)**2)
    w /= w.sum(axis=1, keepdims=True)
    return (w * d).sum(axis=1) / s

campo = lambda x, t: -0.5 * beta(t) * x + 0.5 * beta(t) / sigma(t) * eps(x, t)

def percorri(x, da, a, passi=400):
    ts = np.linspace(da, a, passi + 1)
    for k in range(passi):
        x = x + (ts[k + 1] - ts[k]) * campo(x, ts[k])
    return x

rng = np.random.default_rng(0)
z = rng.normal(size=8)

destinazione = percorri(z.copy(), 1.0, T_MIN)     # f(z, 1): dove si va a finire
print(np.round(destinazione, 4))
# -> [ 1.4842 -1.4845  1.4995  1.4829 -1.4972  1.493   1.5109  1.5051]

# autoconsistenza: fermarsi lungo la strada e ripartire da li'
for t_meta in (0.6, 0.3, 0.1):
    a_meta = percorri(z.copy(), 1.0, t_meta)
    scarto = np.abs(percorri(a_meta, t_meta, T_MIN) - destinazione).max()
    print(t_meta, round(float(scarto), 6))
# -> 0.6 0.000888
# -> 0.3 0.001641
# -> 0.1 0.002068
```

Gli scarti sono dell'ordine del millesimo e vengono dall'errore dei passi
grossolani usati per la prova; la consistenza, invece, vale sulla traiettoria
vera. Una rete addestrata a rispettarla, e vincolata a restituire il proprio
ingresso all'estremo pulito della traiettoria, è un generatore a un passo.

```python
velocita_media = (destinazione - z) / (T_MIN - 1.0)
print(np.round(z + (T_MIN - 1.0) * velocita_media, 4))
# -> [ 1.4842 -1.4845  1.4995  1.4829 -1.4972  1.493   1.5109  1.5051]

print(np.round(z + (T_MIN - 1.0) * campo(z, 1.0), 4))
# -> [ 0.1258 -0.1322  0.6408  0.105  -0.536   0.3618  1.3047  0.9476]
```

Il passo con la velocità media non verifica niente. La velocità media è stata
ricavata dalla destinazione, quindi un passo fatto con essa la riproduce per
un'identità algebrica, $\mathbf{z} + (s-t)\,(\Phi - \mathbf{z})/(s-t) = \Phi$:
quello che il codice stampa è la definizione stessa, e fissa che cosa una rete
a un passo deve imparare. La misura vera è il passo con la velocità istantanea,
che non porta nessun punto sulle due mode. La difficoltà sta quindi nell'imparare
quella media, e non nel campionare.

## Che cosa si perde

I modelli a pochi passi hanno anche dei costi, e i confronti pubblicati non
sempre li mettono in evidenza.

Il primo costo è nella varietà delle immagini, e quanta se ne perde dipende dal
criterio di addestramento più che dal numero di passi. I metodi che fanno
combaciare le distribuzioni minimizzano una KL inversa o una perdita
avversaria. Entrambe puniscono lo studente più quando genera dove il maestro
non ha massa che quando ne ignora una parte, quindi la distribuzione che ne
esce è più concentrata, con buona qualità visiva e meno tipi di immagine
diversi. Nella distillazione progressiva e nei consistency model, che
inseguono la traiettoria, ridursi a una sola valutazione penalizza piuttosto
la qualità del singolo campione.

Il secondo riguarda la controllabilità. Le tecniche della {doc}`sezione su
guida e allineamento </ModelliDiffusione/guida>` agiscono modificando la
direzione a ogni passo; con un passo solo c'è un unico punto in cui
intervenire, e la guida va incorporata nella distillazione invece di essere
applicata durante la generazione. Per questo un modello distillato arriva
spesso con il peso della guida già fissato al suo interno.

Il terzo riguarda i confronti: [il confronto onesto si fa a parità di
valutazioni della rete, e non a parità di passi]{.pt-matita}. Un metodo a due
passi che usa due valutazioni della rete per passo costa quanto uno a quattro
passi, e le tabelle degli articoli non sempre lo dichiarano.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il primo metodo è la distillazione progressiva: uno studente impara a fare
  in un passo il lavoro che il maestro fa in due, e poi diventa a sua volta
  maestro. Dieci giri portano da mille passi a uno, e arrivare a quattro passi
  non costa più che addestrare il modello di partenza. Lo studente però non può
  superare il maestro, perché ne copia i tratti.
- La seconda famiglia chiede un requisito più debole, che riguarda soltanto
  l'insieme: che le immagini prodotte siano distribuite come quelle del
  maestro. Così lo studente può risultare migliore del maestro, perché non è
  obbligato a copiarne gli errori. In compenso tende a dimenticare qualche tipo
  di immagine: la correzione punisce più chi disegna dove il maestro non
  disegnerebbe che chi dimentica.
- La terza famiglia, quella dei consistency model, parte da un'ovvietà: da
  qualunque punto di una traiettoria, la destinazione è la stessa. Una rete a
  cui si chiede di dare sempre la stessa risposta lungo una traiettoria
  diventa un generatore a un passo, e l'ancora che le impedisce la risposta
  banale è il punto di arrivo, dove la risposta si conosce.
- La prima e la terza famiglia sostituiscono la velocità istantanea con una
  grandezza che contiene già l'integrale, cioè la destinazione o la velocità
  media sul tratto. Un passo con la velocità media è esatto per definizione;
  un passo con quella istantanea non lo è, come mostra il banco di prova.
- I costi: meno varietà nelle immagini (soprattutto per chi fa combaciare le
  distribuzioni, mentre chi insegue le traiettorie perde piuttosto nella
  qualità della singola immagine), una guida più difficile da applicare
  durante la generazione, e confronti che vanno letti a parità di valutazioni
  della rete e non di passi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Distillazione progressiva: lo studente riproduce in un passo due passi DDIM
  del maestro, e il procedimento si itera; $K$ iterazioni dividono i passi per
  $2^K$. Richiede una parametrizzazione ben condizionata a entrambi gli
  estremi, di solito la $\mathbf{v}$-prediction, e usa uno schedule del rumore
  a SNR terminale nullo; la qualità del maestro ne è il limite superiore.
- Corrispondenza di distribuzione: si minimizza
  $D_{\mathrm{KL}}(p_\phi\|p_\theta)$, il cui gradiente dipende dalle due
  distribuzioni solo attraverso i punteggi; quello dello studente si stima con
  un modello ausiliario addestrato in linea. Il vincolo è distribuzionale,
  quindi lo studente può superare il maestro; la KL inversa è *mode-seeking*, e
  concentra la distribuzione. DMD2 elimina la regressione sulle coppie del
  maestro, aggiorna il modello del punteggio dello studente più spesso del
  generatore e aggiunge una perdita avversaria su immagini vere.
- Consistency model: si richiede
  $\mathbf{f}_\phi(\mathbf{x}_t,t)= \mathbf{f}_\phi(\mathbf{x}_s,s)$ lungo la
  PF-ODE, con la condizione al contorno
  $\mathbf{f}_\phi(\mathbf{x},\varepsilon)=\mathbf{x}$ imposta dalla
  parametrizzazione $c_{\text{skip}}\mathbf{x}+c_{\text{out}}F_\phi$. Si
  addestra per distillazione, con una rete bersaglio a media mobile, oppure da
  zero; in questo caso la versione migliorata usa come bersaglio la rete stessa
  a gradiente fermato.
- Il quadro unificante è quello delle mappe di flusso: si apprende
  $\Phi_{t\to s}$ invece di $\mathbf{u}_t$. Poiché
  $\Phi_{t\to s}(\mathbf{x}) = \mathbf{x}+(s-t)\bar{\mathbf{u}}$, un passo di
  Eulero con la velocità media è esatto, mentre con quella istantanea l'errore
  è $O((s-t)^2)$. In tempo continuo la consistenza si scrive
  $\partial_t\Phi + (\nabla_{\mathbf{x}}\Phi)\mathbf{u}_t=\mathbf{0}$, e
  contiene un prodotto Jacobiano-vettore.
- I costi da dichiarare: una copertura delle mode inferiore per chi fa
  combaciare le distribuzioni (per chi insegue le traiettorie, una qualità del
  singolo campione inferiore), la guida da incorporare nella distillazione e
  confronti da fare a parità di valutazioni della rete.
```
`````

La guida moltiplica per un peso la differenza fra la risposta ottenuta con la
richiesta e quella ottenuta senza ({doc}`la sezione su Stable Diffusion
</ModelliDiffusione/stable-diffusion>` ne ha dato la formula). Rende così
utilizzabili i modelli che disegnano su richiesta, ma ha un costo sulla
distribuzione dei risultati, e un modello che genera in un passo solo non può
più applicarla passo per passo. La {doc}`sezione su guida e
allineamento </ModelliDiffusione/guida>` misura quel costo e mostra come si
interviene sul modello stesso invece che sulla generazione.
