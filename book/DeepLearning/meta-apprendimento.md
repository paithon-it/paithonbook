---
titolo_ricerca: "Meta-apprendimento: imparare da pochi esempi"
descrizione: "Come si affronta un compito nuovo con pochi esempi: partire da una
  posizione adatta invece che da una risposta, e confrontare invece di
  adattare."
---
# Imparare a imparare in fretta

Si ha un compito nuovo e, per impararlo, soltanto dieci esempi. Che cosa si
può fare?

La risposta più ovvia è prendere una rete già addestrata su tutti i compiti
conosciuti e farle fare ancora pochi passi di addestramento sui dieci
esempi. Questa
strada funziona quando i compiti si somigliano molto, e funziona male quando
la famiglia di compiti è varia. La ragione va contro l'intuizione: una rete
addestrata su tutti i compiti insieme impara la loro media, cioè una sorta di
compito intermedio, e in una famiglia varia il compito intermedio è vicino a
pochi membri della famiglia e lontano da tutti gli altri.

Un'altra strada è il **meta-apprendimento** (*meta-learning*), cioè
l'imparare a imparare. Invece di addestrare una rete a risolvere certi
compiti, la si addestra su una famiglia di compiti perché impari in fretta il
compito successivo. Lo si può fare in due modi: scegliendo il punto di
partenza da cui bastano pochi passi di discesa del gradiente, oppure
scegliendo lo spazio in cui basta confrontare un esempio nuovo con i pochi a
disposizione. I grandi modelli di linguaggio mostrano un terzo modo,
l'apprendimento dal solo contesto della richiesta, di cui si occupa la
{doc}`sezione sui grandi modelli di linguaggio </Transformers/llm>`. Per i
primi due modi vediamo un algoritmo ciascuno: MAML e le reti prototipiche.

## La posizione di partenza, invece della risposta

L'algoritmo che ha dato forma canonica all'idea del punto di partenza è
**MAML** (da *Model-Agnostic Meta-Learning*, meta-apprendimento che non
dipende dal modello). Il suo principio sta nella scelta di che cosa misurare
durante l'addestramento: la prestazione dopo l'adattamento, e non quella della
rete di partenza. Questa scelta richiede un calcolo in più, perché per
correggere il punto di partenza bisogna tenere conto anche dell'effetto dei
passi di adattamento.

`````{tab} Elementare

Un musicista ha suonato per anni il violino, poi la viola, poi il violoncello.
Un giorno si siede davanti a un contrabbasso, che non ha mai toccato, e dopo
cinque minuti riesce già a suonarci qualcosa. Il merito è degli anni passati
sugli altri strumenti ad arco, che gli hanno lasciato le mani, l'orecchio e
il modo di tenere l'arco in una posizione da cui bastano cinque minuti per
cominciare a suonare il contrabbasso.

Rispetto all'apprendimento multi-compito cambia lo scopo dell'allenamento: lì
si imparano più strumenti insieme per suonarli tutti, qui non interessa
suonare bene i primi tre, ma prepararsi a imparare in fretta il quarto.

La differenza può sembrare soltanto di parole, ma cambia il modo di
esercitarsi. Chi vuole suonare bene i tre strumenti si esercita su quei tre.
Chi vuole arrivare pronto al quarto deve invece esercitarsi in un modo
insolito: ogni tanto prende uno strumento messo da parte apposta, lo tratta
come se fosse nuovo, si concede cinque minuti e alla fine ascolta come suona.
Se suona male, [a essere corretta non è la tecnica usata in quei cinque
minuti, ma la posizione di partenza da cui erano cominciati]{.pt-matita}.

Si capisce così perché la strada ovvia fallisce quando la famiglia di
strumenti è varia. Chi si esercita sempre e soltanto a suonare bene i tre
strumenti che ha, senza mai provare a ripartire da zero su un quarto, finisce
per costruirsi una posizione buona per quei tre e per nient'altro, comoda ma
rigida. Da una posizione così, cinque minuti non bastano per imparare il
quarto.

Le cose vanno anche peggio se, nei cinque minuti, le correzioni sono decise.
Quella posizione comoda è un compromesso fra tanti piccoli aggiustamenti che
si bilanciano fra loro. Chi la occupa e prova a cambiarla in fretta, con
correzioni decise verso il contrabbasso, ne rompe l'equilibrio:
invece di avvicinarsi al nuovo strumento si ritrova scomposto, e dopo i cinque
minuti suona peggio di quando ha cominciato. Con correzioni più caute
migliora, ma di poco. Chi invece ha scelto la propria posizione apposta per
potersi muovere, con le stesse correzioni decise si avvicina al contrabbasso
in cinque minuti.

C'è però un limite netto: tutto questo vale finché il quarto strumento è
ancora uno strumento ad arco. Se a quel musicista metti in mano una tromba, la
posizione delle mani non gli serve a niente: nel migliore dei casi non aiuta
né danneggia, nel peggiore gli lascia abitudini da disimparare, e i cinque
minuti diventano sei mesi.

Una posizione di partenza è quindi buona per una famiglia di strumenti,
scelta da chi organizza l'allenamento: è lui a decidere da quale gruppo
pescare gli strumenti su cui esercitarsi, e con quella scelta promette che il
nuovo strumento verrà dallo stesso gruppo.

`````

`````{tab} Superiore

MAML {cite}`finn2017maml` non prescrive alcuna architettura, e per questo si
dice *model-agnostic*: si applica a qualunque modello addestrato per discesa
del gradiente, e gli autori lo provano infatti su regressione,
classificazione e apprendimento per rinforzo.

Consideriamo una **distribuzione di compiti** $p(\mathcal{T})$, cioè una
famiglia da cui i compiti si estraggono a caso, invece di un compito solo.
L'ottimizzazione si svolge su due livelli.

Il **ciclo interno** simula l'adattamento: si estrae a caso un compito
$\mathcal{T}_i$, se ne prendono $k$ esempi e, a partire dai parametri correnti
$\theta$, si eseguono uno o pochi passi di discesa del gradiente:

$$
\theta_i' = \theta - \alpha \nabla_\theta \mathcal{L}^{\text{s}}_{\mathcal{T}_i}(\theta) ,
$$

dove $\alpha$ è il passo interno e $\mathcal{L}^{\text{s}}_{\mathcal{T}_i}$ è
la loss calcolata sui $k$ esempi usati per l'adattamento. Il **ciclo
esterno** [aggiorna $\theta$ valutando i parametri adattati, e non $\theta$
stesso]{.pt-matita}:

$$
\theta \leftarrow \theta - \beta \nabla_\theta
\sum_{\mathcal{T}_i \sim p(\mathcal{T})}
\mathcal{L}^{\text{q}}_{\mathcal{T}_i}(\theta_i') ,
$$

dove $\beta$ è il passo esterno e $\mathcal{L}^{\text{q}}_{\mathcal{T}_i}$ è
la loss calcolata su esempi nuovi dello stesso compito. Si calcola quindi
il gradiente rispetto a $\theta$ di una loss valutata in $\theta_i'$, che è
a sua volta una funzione di $\theta$.

Poiché il gradiente deve attraversare il passo di adattamento, nel calcolo
compaiono le derivate seconde, che costituiscono il costo principale
dell'algoritmo. Con un solo passo interno, infatti, la regola della catena dà

$$
\nabla_\theta\,\mathcal{L}^{\text{q}}_{\mathcal{T}_i}(\theta_i') = \big(\mathbf{I} - \alpha\,\nabla^2_\theta \mathcal{L}^{\text{s}}_{\mathcal{T}_i}(\theta)\big)\,\nabla_{\theta'}\mathcal{L}^{\text{q}}_{\mathcal{T}_i}(\theta')\big|_{\theta' = \theta_i'},
$$

dove $\nabla^2_\theta$ è l'hessiana della loss interna, cioè di quella
usata per l'adattamento, mentre il gradiente a destra è quello della loss
esterna. L'hessiana non viene mai costruita per intero: basta il suo prodotto
per un vettore, che richiede un secondo passaggio all'indietro. Per derivare
attraverso $m$ passi interni, però, bisogna conservare in memoria il grafo di
calcolo di tutti gli $m$ passi, e la memoria occupata cresce linearmente con
$m$.

La versione del primo ordine, già sperimentata nel lavoro originale, trascura
il termine con l'hessiana e usa
$\nabla_{\theta'}\mathcal{L}^{\text{q}}_{\mathcal{T}_i}(\theta_i')$ come se
$\theta_i'$ non dipendesse da $\theta$. In un esperimento di classificazione
di immagini gli autori la trovano quasi equivalente alla versione completa,
e più veloce.

Reptile {cite}`nichol2018first` rinuncia anche a quel gradiente: esegue
$m > 1$ passi interni e sposta $\theta$ verso i parametri ottenuti,
$\theta \leftarrow \theta + \beta\,(\theta_i^{(m)} - \theta)$. Il numero di
passi è essenziale: con un passo solo l'aggiornamento diventa
$\theta - \alpha\beta\,\nabla_\theta\mathcal{L}_{\mathcal{T}_i}(\theta)$,
cioè la discesa del gradiente sulla loss media dei compiti, e sono i passi
successivi a introdurre i termini che premiano l'adattamento.

L'obiettivo così costruito afferma che «$\theta$ è un punto da cui pochi
passi bastano», e non che «$\theta$ dà buoni risultati sui compiti visti». Le
due proprietà sono diverse, e la prima si ottiene soltanto scrivendola nella
funzione obiettivo. La proprietà ottenuta vale però per pochi passi di una
lunghezza precisa, perché $\theta$ è ottimizzato per il passo $\alpha$ del
ciclo interno. Un altro punto di partenza può richiedere un passo diverso:
nel confronto dell'articolo la rete addestrata su tutti i compiti si adatta
con un passo calibrato appositamente per lei, e non con quello di MAML
{cite}`finn2017maml`.

La valutazione segue un formato specifico, detto **$N$-way $k$-shot**. Si
costruisce un compito con $N$ classi e $k$ esempi per classe, si fornisce al
modello l’**insieme di supporto** (*support set*), cioè gli $N \cdot k$ esempi
su cui adattarsi, e lo si interroga poi sull’**insieme di interrogazione**
(*query set*). In questo modo si misura la prestazione dopo l'adattamento, che
è una grandezza diversa dalla prestazione del modello così com'è; per questo
la generalizzazione ordinaria fra addestramento e prova non basta a
descriverla.

Anche le due loss di MAML si calcolano su questi due insiemi: quella del
ciclo interno sull'insieme di supporto, quella del ciclo esterno sull'insieme
di interrogazione, che non contiene gli esempi usati per l'adattamento.

Il punto di rottura sta nella parola *distribuzione*: tutto il metodo poggia
sull'ipotesi che il compito di prova sia estratto da $p(\mathcal{T})$. Su un
compito fuori distribuzione l'inizializzazione appresa non ha alcuna ragione
di essere migliore di una casuale, e può anzi essere peggiore, perché codifica
regolarità che lì non valgono. Per questo motivo la definizione della
famiglia è parte del progetto, e non un dettaglio dell'esperimento.

La famiglia su cui il metodo fu presentato, la stessa che usa il codice
dell'esperimento sulle onde, è $p(\mathcal{T}) = \{\,x \mapsto A\sin(x +
\varphi)\,\}$ con $A \sim \mathcal{U}[0{,}1,\,5]$ e $\varphi \sim
\mathcal{U}[0,\pi)$. La media di questa famiglia si calcola in forma chiusa, e
permette di prevedere che cosa imparerà il termine di paragone, cioè la rete
addestrata su tutta la famiglia. Poiché
$\mathbb{E}_\varphi[\sin(x+\varphi)] = \frac{2}{\pi}\cos x$, si ha

$$
\mathbb{E}_{\mathcal{T}}\big[f_{\mathcal{T}}(x)\big]
= \mathbb{E}[A]\cdot\frac{2}{\pi}\cos x \approx 1{,}62\cos x ,
$$

cioè una sola cosinusoide, di ampiezza ridotta. Anche questa cosinusoide
appartiene alla famiglia ($A = 1{,}62$, $\varphi = \pi/2$, entrambi
all'interno del rispettivo intervallo), ma è un membro solo, e approssima bene
soltanto i pochi membri che le stanno vicino. Una rete addestrata
congiuntamente su $p(\mathcal{T})$ converge verso questa cosinusoide, e da lì
tutte le altre onde sono lontane.

`````

### In pratica: dieci punti su un'onda mai vista

L'esperimento con cui MAML fu presentato usa la famiglia più semplice
che si possa disegnare: le onde, o *sinusoidi*, cioè le curve che salgono e
scendono con regolarità. Hanno tutte la stessa forma, ma ciascuna ha una
propria ampiezza (l'altezza) e una propria fase (il punto di partenza). Sono
un buon banco di prova perché si somigliano, essendo tutte onde, e allo stesso
tempo sono diverse: una può essere alta e cominciare in cima, un'altra bassa e
cominciare in fondo. Il compito è stabilire *quale* onda sia, dopo averne
visti dieci punti.

Poiché la media della famiglia è calcolabile, si può anche prevedere che
cosa imparerà la rete allenata su tutte le onde insieme, che farà da termine
di paragone. Sommando tutte le onde della famiglia e dividendo per il loro
numero resta un'onda sola, più bassa della maggior parte delle altre; le
onde non si annullano del tutto, perché i loro punti di partenza coprono
soltanto mezzo giro. Quest'onda media sta più o meno a metà strada fra tutte,
e per questo è vicina a poche onde e lontana da tutte le altre. La rete
allenata su tutte le onde insieme converge lì.

Confrontiamo tre punti di partenza: una rete inizializzata a caso, una
allenata su tutte le onde insieme e una meta-addestrata. Tutte e tre ricevono
lo stesso adattamento, cioè cinque passi di discesa del gradiente sui dieci
punti: vogliamo sapere da quale punto di partenza quei passi funzionano.
Alla rete allenata su tutte le onde diamo poi una seconda possibilità, con
passi più corti, perché la lunghezza di passo adatta a un punto di partenza
può non esserlo per un altro.

```python
import torch

torch.set_num_threads(1)   # su una macchina carica i thread si ostacolano

def pesi(gen, misure=((1, 40), (40, 40), (40, 1))):
    """La rete come lista esplicita di tensori: serve perche' il ciclo interno
    deve produrre una lista NUOVA di parametri, senza toccare quella vecchia."""
    p = []
    for entra, esce in misure:
        w = torch.randn(entra, esce, generator=gen) * (2.0 / entra) ** 0.5
        p += [w.requires_grad_(), torch.zeros(esce, requires_grad=True)]
    return p

def rete(x, p):
    h = torch.relu(x @ p[0] + p[1])
    h = torch.relu(h @ p[2] + p[3])
    return h @ p[4] + p[5]

def compito(gen):
    """Un membro della famiglia: ampiezza e fase sorteggiate."""
    A = torch.rand(1, generator=gen) * 4.9 + 0.1
    fase = torch.rand(1, generator=gen) * torch.pi
    return lambda x: A * torch.sin(x + fase)

def punti(f, n, gen):
    x = torch.rand(n, 1, generator=gen) * 10 - 5
    return x, f(x)

def adatta(p, x, y, passi, alfa, grafo):
    """Il ciclo interno. Con grafo=True la catena resta derivabile, ed e' cio'
    che permette al ciclo esterno di derivare ATTRAVERSO l'adattamento."""
    for _ in range(passi):
        perdita = ((rete(x, p) - y) ** 2).mean()
        g = torch.autograd.grad(perdita, p, create_graph=grafo)
        p = [w - alfa * gw for w, gw in zip(p, g)]
    return p

ITER, LOTTO = 5000, 8

# --- meta-addestramento: si valuta il DOPO, non l'adesso
gen = torch.Generator().manual_seed(1)
maml = pesi(gen)
opt = torch.optim.Adam(maml, lr=1e-3)
for _ in range(ITER):
    perdita = 0.0
    for _ in range(LOTTO):
        f = compito(gen)
        xs, ys = punti(f, 10, gen)      # insieme di supporto
        xq, yq = punti(f, 10, gen)      # insieme di interrogazione
        adattati = adatta(maml, xs, ys, 1, 0.01, grafo=True)
        perdita = perdita + ((rete(xq, adattati) - yq) ** 2).mean()
    opt.zero_grad(); (perdita / LOTTO).backward(); opt.step()

# --- il termine di paragone: la stessa rete allenata su TUTTE le sinusoidi
gen2 = torch.Generator().manual_seed(1)
insieme = pesi(gen2)
opt2 = torch.optim.Adam(insieme, lr=1e-3)
for _ in range(ITER):
    perdita = 0.0
    for _ in range(LOTTO):
        f = compito(gen2)
        x, y = punti(f, 20, gen2)
        perdita = perdita + ((rete(x, insieme) - y) ** 2).mean()
    opt2.zero_grad(); (perdita / LOTTO).backward(); opt2.step()

# --- la prova: 100 sinusoidi mai viste, cinque passi per ogni partenza
import statistics
prova = torch.linspace(-5, 5, 200).reshape(-1, 1)
righe = {}
caso = pesi(torch.Generator().manual_seed(3))
partenze = (("a caso", caso, 0.01), ("allenata su tutte", insieme, 0.01),
            ("MAML", maml, 0.01), ("allenata, alfa 0.001", insieme, 0.001))
for etichetta, p0, alfa in partenze:
    g = torch.Generator().manual_seed(7)      # le stesse 100 sinusoidi per tutti
    prima, dopo = [], []
    for _ in range(100):
        f = compito(g)
        xs, ys = punti(f, 10, g)
        with torch.no_grad():
            prima.append(((rete(prova, p0) - f(prova)) ** 2).mean().item())
        p1 = adatta([w.detach().requires_grad_() for w in p0],
                    xs, ys, 5, alfa, grafo=False)
        with torch.no_grad():
            dopo.append(((rete(prova, p1) - f(prova)) ** 2).mean().item())
    righe[etichetta] = (statistics.median(prima), statistics.median(dopo),
                        sum(1 for a, b in zip(prima, dopo) if b < a))

print("errore quadratico mediano su 100 sinusoidi mai viste")
print("(mediano e non medio: una singola divergenza rende la media inutile)")
print(f"   {'':20s} {'prima':>8s} {'dopo 5 passi':>13s}   migliora in")
for etichetta, (a, b, quante) in righe.items():
    print(f"   {etichetta:20s} {a:8.2f} {b:13.2f}   {quante:3d} casi su 100")

with torch.no_grad():
    u = rete(prova, insieme)
    print(f"\nla rete allenata su tutte oscilla fra {u.min():.2f} e {u.max():.2f}:")
    print("e' la media della famiglia: un'onda sola, di ampiezza ridotta")
```

```text
errore quadratico mediano su 100 sinusoidi mai viste
(mediano e non medio: una singola divergenza rende la media inutile)
                           prima  dopo 5 passi   migliora in
   a caso                   4.14          4.87    59 casi su 100
   allenata su tutte        1.88          3.45    30 casi su 100
   MAML                     1.60          0.34    97 casi su 100
   allenata, alfa 0.001     1.88          1.18    99 casi su 100

la rete allenata su tutte oscilla fra -1.61 e 1.75:
e' la media della famiglia: un'onda sola, di ampiezza ridotta
```

I numeri della tabella sono errori: più sono bassi, più la curva prevista è
vicina all'onda vera. Il risultato più sorprendente sta nella colonna di
sinistra, «prima»: senza adattamento la rete meta-addestrata ($1{,}60$) e
quella allenata su tutte le onde ($1{,}88$) hanno errori vicini. Nessuna delle
due dà una buona previsione, perché entrambe sono curve che non seguono
alcuna onda in particolare: la seconda, ad esempio, oscilla fra $-1{,}61$ e
$1{,}75$, cioè attorno alla curva media della famiglia. Prima
dell'adattamento, dunque, il meta-addestramento non ha prodotto un modello
molto migliore.

Con cinque passi di lunghezza $\alpha = 0{,}01$ sui dieci punti, l'errore
della rete meta-addestrata scende da $1{,}60$ a $0{,}34$, e diminuisce in
novantasette onde su cento. Gli stessi passi portano invece l'errore della
rete allenata su tutte le onde da $1{,}88$ a $3{,}45$, e lo riducono soltanto
in trenta onde: da quel punto di partenza, passi di quella lunghezza
peggiorano la previsione. La curva media è il punto in cui l'addestramento su
tutte le onde si è fermato, e cinque passi lunghi, diretti verso un'onda
precisa, portano la rete fuori di lì senza farla arrivare a quell'onda.

Con passi più corti, di lunghezza $\alpha = 0{,}001$, anche la rete allenata
su tutte le onde migliora, in novantanove onde su cento, ma il suo errore
scende soltanto da $1{,}88$ a $1{,}18$, e resta più di tre volte quello della
rete meta-addestrata, che è stata costruita perché funzionassero i passi
lunghi.

In definitiva, [ciò che il meta-addestramento ottimizza non si vede
osservando la rete così com'è, ma soltanto guardando che cosa le succede
mentre si adatta]{.pt-matita}: la prestazione dopo l'adattamento è appunto la
grandezza che compare nella funzione obiettivo.

La tabella riporta mediane e non medie perché, con passi di lunghezza fissa,
capita che su qualche onda i cinque passi divergano, e un solo caso di questo
tipo basta a dominare la media di cento numeri.

La riga della rete inizializzata a caso sembra contraddittoria: la rete
migliora in cinquantanove casi su cento, eppure la mediana dopo i cinque passi
($4{,}87$) è peggiore di quella di partenza ($4{,}14$). La contraddizione è
solo apparente: le due colonne sono mediane calcolate su due insiemi diversi
di cento numeri, e non la mediana delle differenze; inoltre, da un punto di
partenza casuale i miglioramenti sono piccoli, mentre i peggioramenti
(quarantuno casi su cento) sono enormi.

I numeri dell'intero esperimento dipendono dal seme del
meta-addestramento. Se si cambia il `manual_seed(1)` da cui parte,
l'andamento del confronto resta lo stesso (con passi lunghi la rete
meta-addestrata migliora e quella allenata su tutte le onde peggiora), ma i
valori cambiano. Con alcuni semi, e con questo numero di iterazioni, il
meta-addestramento riesce solo in parte: l'errore della rete meta-addestrata
si ferma molto più in alto di $0{,}34$, fino a superare quello della rete
allenata su tutte le onde e adattata con passi corti.

## Confrontare invece di adattare

Davanti al compito nuovo, MAML adatta la rete: esegue qualche passo di
discesa del gradiente a partire da un punto scelto bene. Per la
classificazione con pochi esempi esistono altri metodi, che al momento della
prova non adattano niente. Questi metodi imparano prima uno spazio
in cui le classi si riconoscono per vicinanza, e poi risolvono il compito
nuovo per confronto.

La forma più semplice è quella delle **reti prototipiche**
(*prototypical networks*) di Snell, Swersky e Zemel
{cite}`snell2017prototypical`. Ogni classe è rappresentata dal suo
**prototipo**, cioè dalla media dei suoi esempi di supporto nello spazio
appreso, e un esempio nuovo viene assegnato alla classe del prototipo più
vicino. L’allenamento a episodi, cioè su compiti con $N$ classi e $k$ esempi
per classe (*$N$-way $k$-shot*) estratti a caso come quelli della prova,
proviene dalle *matching networks* di Vinyals e colleghi
{cite}`vinyals2016matching`.

`````{tab} Elementare

Il portiere di un grande albergo ha visto passare migliaia di facce, e ha
imparato a quali particolari fare attenzione: la distanza fra gli occhi, la
forma del naso e quella del mento. Ha imparato anche quali particolari
trascurare: i capelli, che la gente cambia; gli occhiali, che si tolgono; la
luce della hall, che non è mai la stessa.

Stamattina arrivano cinque ospiti nuovi, e il portiere vede la faccia di
ciascuno una volta sola, al banco. Nel pomeriggio uno di loro rientra, e lui
lo saluta per nome. [Per riconoscerlo non ha imparato niente di nuovo: ha
confrontato la sua faccia con le cinque viste al mattino]{.pt-matita}. Un
portiere al primo giorno di lavoro confronterebbe ogni particolare, senza
distinguere quelli che contano, e un ospite che rientra con il cappello e il
sole alle spalle gli sembrerebbe un’altra persona.

In numeri, di una faccia si possono prendere quaranta misure, e l’occhio
allenato ne considera poche. È come se il portiere
disponesse le facce per somiglianza: vicine quelle che si somigliano nei
particolari che contano, lontane le altre. Questa disposizione delle facce si
chiama **spazio appreso**.

Se di un ospite ha visto la faccia più volte, il portiere se ne fa un ritratto
medio, il suo prototipo, e chi entra viene riconosciuto come l’ospite al cui
ritratto somiglia di più; se la faccia vista è una sola, il ritratto è quella
faccia. Fra due ospiti, quindi, il confine cade a metà strada fra i due
ritratti.

Il suo occhio si è allenato ripetendo molte volte la prova vera: cinque facce
scelte a caso e viste una volta sola (gli *esempi di supporto*), poi altre
facce da attribuire alle cinque. Ogni prova di questo tipo si chiama
**episodio**. Quando il portiere sbagliava, non correggeva ciò che sapeva di
quelle cinque persone, che il giorno dopo erano già partite, ma il suo modo di
guardare. Per questo quel modo di guardare funziona anche con gli ospiti di
domani, purché si distinguano per gli stessi particolari.

Davanti a due gemelle identiche che si distinguono soltanto per il taglio dei
capelli, però, il portiere guarda con grande sicurezza i particolari
sbagliati, perché ha imparato a trascurare i capelli, e sbaglia più
del principiante, che almeno guarda tutto.

`````

`````{tab} Superiore

Sia $f_\theta : \mathbb{R}^d \to \mathbb{R}^{d'}$ la rete che porta un esempio
nello spazio appreso. Consideriamo un episodio in cui ognuna delle $N$ classi
ha un insieme di supporto $S_j$. Il prototipo della classe $j$ è

$$
\mathbf{c}_j = \frac{1}{\lvert S_j \rvert}
\sum_{\mathbf{x} \in S_j} f_\theta(\mathbf{x}),
$$

e a un esempio d’interrogazione il modello assegna la probabilità

$$
p_\theta(y = j \mid \mathbf{x}) =
\frac{\exp\big(-\lVert f_\theta(\mathbf{x}) - \mathbf{c}_j \rVert^2\big)}
{\sum_{j'=1}^{N}
\exp\big(-\lVert f_\theta(\mathbf{x}) - \mathbf{c}_{j'} \rVert^2\big)} .
$$

Si minimizza $-\log p_\theta(y \mid \mathbf{x})$ sugli esempi d’interrogazione
(le domande) di episodi estratti a caso fra le classi di addestramento. Gli
episodi hanno lo stesso formato $N$-way $k$-shot della prova, come nelle
matching networks {cite}`vinyals2016matching`. Snell e colleghi trovano però
vantaggioso addestrare con più classi per episodio di quante ne avrà la
prova, mantenendo lo stesso numero di esempi per classe
{cite}`snell2017prototypical`.

[Al momento della prova non si esegue alcun passo di gradiente: si calcolano
soltanto $N$ medie e $N$ distanze]{.pt-matita}. Rispetto a MAML cambiano il
costo e il campo di applicazione. Il costo è minore, perché non ci sono né il
ciclo interno né le derivate seconde; il campo è più ristretto, perché il
metodo è pensato per la classificazione, mentre MAML si applica anche alla
regressione e all'apprendimento per rinforzo.

Osserviamo che, con la distanza euclidea al quadrato, il classificatore è
lineare nello spazio appreso. Posto $\mathbf{z} = f_\theta(\mathbf{x})$, si ha

$$
-\lVert\mathbf{z} - \mathbf{c}_j\rVert^2 = 2\,\mathbf{c}_j^{\!\top}\mathbf{z}
- \lVert\mathbf{c}_j\rVert^2 - \lVert\mathbf{z}\rVert^2 ,
$$

e l’ultimo termine è uguale per tutte le classi, quindi non influisce sulla
scelta della classe. Ne segue che il confine fra due classi è l’iperpiano che
biseca il segmento fra i loro prototipi, e che la non linearità, se serve, sta
tutta in $f_\theta$.

Gli autori giustificano la scelta della media come prototipo con le
divergenze di Bregman, di cui la distanza euclidea al quadrato è un caso
particolare, e nei loro esperimenti questa distanza funziona molto meglio del
coseno. Come spiegazione propongono una congettura: il coseno non è una
divergenza di Bregman. Con $k = 1$ il prototipo è l’esempio stesso, e a parità
di distanza e di embedding il metodo coincide con le matching networks, che
però nella forma pubblicata usano il coseno.

Nel codice dell'esperimento l’embedding è lineare,
$f_\theta(\mathbf{x}) = \mathbf{W}\mathbf{x}$, e il gradiente si può scrivere
in forma chiusa, senza ricorrere ad autograd. Indichiamo con
$\mathbf{u}_{qj}$ lo scarto fra la domanda $q$ e la media del supporto della
classe $j$, misurate entrambe nello spazio di partenza. Il logit è allora
$-\lVert\mathbf{W}\mathbf{u}_{qj}\rVert^2$, e

$$
\nabla_{\mathbf{W}}\mathcal{L} = -2\,\mathbf{W} \sum_{q,j} g_{qj}\,
\mathbf{u}_{qj}\mathbf{u}_{qj}^{\!\top},
$$

dove $g_{qj}$ è la derivata della loss rispetto al logit, cioè la
probabilità meno l’indicatrice della classe giusta, divisa per il numero di
domande. Si noti che imparare $\mathbf{W}$ equivale a imparare la metrica
$\mathbf{W}^{\!\top}\mathbf{W}$.

Il punto di rottura è lo stesso di MAML, trasferito dall’inizializzazione allo
spazio appreso. La rete $f_\theta$ impara le direzioni che separano le classi
della distribuzione di addestramento; su classi che si distinguono lungo altre
direzioni può avere schiacciato quelle che servono.

`````

Per mettere alla prova le reti prototipiche costruiamo una famiglia di classi
in cui è chiaro che cosa ci sia da imparare. Ogni esempio è descritto da
quaranta misure, ma i centri delle classi variano soltanto lungo quattro
*direzioni*, cioè lungo quattro combinazioni fisse di quelle misure, mentre il
rumore è presente su tutte e quaranta le misure.

Lo spazio appreso è dato dalla matrice $\mathbf{W}$, una tabella di numeri
che trasforma le quaranta misure di ogni esempio. La matrice si addestra a
episodi su 64 classi, con cinque classi per episodio e un esempio ciascuna
(5-way 1-shot); l'addestramento resta a un esempio per classe anche quando la
prova ne fornirà cinque. Snell e colleghi consigliano di usare lo stesso
numero di esempi in addestramento e in prova; qui lo si tiene a uno per
semplicità. Infine la si prova su 64 classi mai viste della stessa famiglia e
su 64 classi di una famiglia diversa, che ha le sue quattro direzioni
orientate altrove.

```python
import numpy as np

rng = np.random.default_rng(0)
d, r = 40, 4                   # quaranta misure, e contano quattro direzioni
# le direzioni che contano, e quelle di un'altra famiglia
famiglia = np.linalg.qr(rng.normal(size=(d, r)))[0]
altra = np.linalg.qr(rng.normal(size=(d, r)))[0]

def classi(n, direzioni):
    """n centri di classe, sparsi soltanto lungo le direzioni date."""
    return rng.normal(0, 3, (n, r)) @ direzioni.T

def episodio(centri, k, q=5, N=5):
    """N classi a caso, k esempi di supporto e q domande per ciascuna."""
    scelte = centri[rng.choice(len(centri), N, replace=False)]
    # il rumore sta su tutte le misure
    supporto = scelte[:, None] + rng.normal(0, 1, (N, k, d))
    domande = scelte[:, None] + rng.normal(0, 1, (N, q, d))
    return supporto, domande.reshape(-1, d), np.repeat(np.arange(N), q)

def accuratezza(W, centri, k, episodi=1000):
    giuste = totale = 0
    for _ in range(episodi):
        S, Q, y = episodio(centri, k)
        prototipi = S.mean(1) @ W.T            # nello spazio appreso
        dist = (((Q @ W.T)[:, None] - prototipi[None]) ** 2).sum(-1)
        giuste, totale = giuste + (dist.argmin(1) == y).sum(), totale + len(y)
    return giuste / totale

base = classi(64, famiglia)                    # le classi dell'addestramento
W = np.eye(d)                     # si parte dalle misure così come sono
for _ in range(2000):             # addestramento a episodi, 5-way 1-shot
    S, Q, y = episodio(base, 1)
    U = Q[:, None, :] - S.mean(1)[None]        # domanda meno prototipo
    logit = -((U @ W.T) ** 2).sum(-1)
    p = np.exp(logit - logit.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[np.arange(len(y)), y] -= 1               # g: probabilità meno indicatrice
    M = np.einsum("qk,qki,qkj->ij", p / len(y), U, U)
    W += 0.01 * 2 * W @ M                      # il gradiente è -2 W M

nuove, estranee = classi(64, famiglia), classi(64, altra)
for nome, centri in [("classi nuove, stessa famiglia", nuove),
                     ("classi di un'altra famiglia", estranee)]:
    for k in (1, 5):
        grezze = accuratezza(np.eye(d), centri, k)
        apprese = accuratezza(W, centri, k)
        print(f"{nome}, {k}-shot: misure grezze {grezze:.1%},"
              f" spazio appreso {apprese:.1%}")
resto = np.linalg.svd(famiglia, full_matrices=True)[0][:, r:]   # le altre 36
dentro = np.linalg.norm(W @ famiglia) / np.sqrt(r)
fuori = np.linalg.norm(W @ resto) / np.sqrt(d - r)
print(f"fattore medio: {dentro:.2f} sulle 4 direzioni che contano,"
      f" {fuori:.2f} sulle altre 36")
```

```text
classi nuove, stessa famiglia, 1-shot: misure grezze 76.1%, spazio appreso 88.6%
classi nuove, stessa famiglia, 5-shot: misure grezze 91.2%, spazio appreso 95.6%
classi di un'altra famiglia, 1-shot: misure grezze 79.1%, spazio appreso 64.7%
classi di un'altra famiglia, 5-shot: misure grezze 92.3%, spazio appreso 80.6%
fattore medio: 0.53 sulle 4 direzioni che contano, 0.17 sulle altre 36
```

Sulle classi nuove della stessa famiglia lo spazio appreso porta
l'accuratezza da 76,1% a 88,6% con un solo esempio per classe, e da 91,2% a
95,6% con cinque esempi. Il guadagno è maggiore con un esempio solo: lì il
rumore pesa di più, perché non c'è una media di più esempi ad attenuarlo, e
scartare le misure che non contano è più utile.

I fattori medi mostrano che cosa la matrice ha imparato, senza che nessuno
glielo avesse indicato. Le differenze lungo le quattro direzioni che contano
risultano moltiplicate in media per 0,53, quelle lungo le altre trentasei per
0,17, cioè circa tre volte più piccole; all'inizio il fattore valeva uno per
tutte le direzioni, perché la matrice di partenza lascia le misure così come
sono. La matrice ha quindi schiacciato le direzioni che non servivano.

Sulle classi dell’altra famiglia, invece, lo stesso schiacciamento cade sulle
direzioni sbagliate, e lo spazio appreso fa peggio delle misure grezze: 64,7%
contro 79,1% con un esempio per classe, 80,6% contro 92,3% con cinque.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il meta-apprendimento non allena una rete a risolvere i compiti che ha già
  visto: la allena perché il compito successivo, di cui si hanno soltanto
  dieci esempi, si impari in fretta, partendo da una posizione scelta bene
  oppure confrontando gli esempi nuovi con i pochi visti.
- L'allenamento è volutamente insolito: si prende un compito messo da parte,
  ci si concedono pochi passi di adattamento e si guarda il risultato dopo
  quei passi. A migliorare è quel «dopo», non il «prima».
- La strada ovvia, cioè allenare una rete sola su tutti i compiti insieme e
  poi riaddestrarla per pochi passi, fallisce quando la famiglia è varia.
  Quella rete impara infatti la media dei compiti, e la media di una famiglia
  varia è vicina a pochi suoi membri e lontana da tutti gli altri: sulle onde
  dell'esperimento è un'onda bassa, sempre la stessa. C'è poi una seconda
  difficoltà: quella curva media è una posizione comoda dove stare fermi, e
  pochi passi decisi portano la rete fuori di lì e la lasciano a metà strada,
  cioè peggiorano invece di migliorare; con passi più cauti la rete migliora,
  ma poco.
- Il confine è la famiglia: una posizione di partenza è buona per gli
  strumenti della stessa famiglia. Su un compito che sta fuori non aiuta, e
  può perfino portare con sé abitudini da disimparare.
- L’altra strada non adatta niente: impara che cosa guardare, e davanti alle
  classi nuove si limita a confrontare. Ogni classe è rappresentata dal
  ritratto medio dei suoi esempi, e un esempio nuovo viene assegnato al
  ritratto più somigliante. Funziona per le classi della stessa famiglia; con
  classi che si distinguono per altri particolari, guarda nel posto sbagliato.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- MAML {cite}`finn2017maml` ottimizza un'inizializzazione $\theta$ su due
  livelli: il ciclo interno esegue l'adattamento, $\theta_i' = \theta -
  \alpha\nabla_\theta\mathcal{L}^{\text{s}}_{\mathcal{T}_i}(\theta)$, e il
  ciclo esterno aggiorna $\theta$ in base alla loss calcolata in $\theta_i'$
  su esempi nuovi dello stesso compito. Poiché il gradiente attraversa
  l'adattamento, compaiono le derivate seconde, che sono il costo principale
  del metodo.
- L'obiettivo ottimizzato è la prestazione dopo l'adattamento, una proprietà
  diversa dalla prestazione del modello così com'è, che si ottiene soltanto
  scrivendola nella funzione obiettivo.
- *Model-agnostic* indica che basta un modello addestrabile per discesa del
  gradiente: gli autori lo provano su regressione, classificazione e
  apprendimento per rinforzo.
- La valutazione usa il formato $N$-way $k$-shot, con un insieme di supporto
  e uno di interrogazione, perché ciò che va misurato è la velocità di
  adattamento, e non la generalizzazione ordinaria.
- Il punto di rottura sta nella distribuzione $p(\mathcal{T})$: su un compito
  che non proviene da essa l'inizializzazione non ha ragione di aiutare, e può
  nuocere.
- Le reti prototipiche imparano $f_\theta$ a episodi e assegnano ogni esempio
  alla classe del prototipo più vicino, cioè della media del supporto. Non
  hanno un ciclo interno, con la distanza euclidea al quadrato danno un
  classificatore lineare nello spazio appreso, e hanno lo stesso punto di
  rottura di MAML, le classi fuori dalla distribuzione di addestramento
  {cite}`snell2017prototypical`.
```
`````

Ciò che una rete profonda conserva da un compito all'altro è una scala di
descrizioni, che va dal bordo grezzo alla forma intera. Le convoluzioni hanno
adattato questa scala alle immagini, gli accorgimenti dell'addestramento
l'hanno resa raggiungibile anche con molti strati, e le architetture storiche
l'hanno fatta crescere contenendo i costi. L'apprendimento multi-compito la fa
servire a più compiti insieme, e il meta-apprendimento la prepara perché un
compito nuovo si impari in pochi passi, o con un semplice confronto. Il
capitolo sulla {doc}`visione artificiale </VisioneArtificiale/overview>` la
applica a un solo dominio, quello delle immagini.
