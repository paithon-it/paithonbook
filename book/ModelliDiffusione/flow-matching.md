---
titolo_ricerca: "Flow matching: scegliere la strada dal rumore al dato"
descrizione: "Come funziona il flow matching: invece di rovinare un dato si
  trasporta una distribuzione in un'altra, scegliendo il percorso più semplice,
  una retta."
---
# Flow matching: scegliere la strada invece di ereditarla

Nel 1781 Gaspard Monge presenta all'Accademia delle Scienze di Parigi una
memoria sulla *théorie des déblais et des remblais*, cioè sugli sterri e sui
riporti. Il problema nasce in un cantiere: un mucchio di terra di una certa
forma va spostato per ottenerne uno di forma diversa, e ogni badilata costa una
fatica proporzionale alla distanza a cui la terra viene portata. Monge cerca il
piano di trasporto che costa meno. La domanda si rivelerà molto più profonda
del cantiere da cui era nata. Ci vorranno centosessant'anni perché Leonid
Kantorovič la riformuli in una forma che si sa risolvere. Quella
riformulazione fa parte del lavoro sull'impiego ottimale delle risorse per cui,
nel 1975, Kantorovič riceverà il premio Nobel per l'economia.

Vista nel suo insieme, anche la diffusione appartiene a questa famiglia di
problemi. Le distribuzioni in gioco sono due, il rumore gaussiano
$p_{\text{prior}}$ e i dati $p_{\text{dati}}$, come due mucchi di terra di forma
diversa, e generare significa trasportare la prima distribuzione sulla seconda.
La {doc}`sezione sul limite continuo </ModelliDiffusione/sde-e-ode>` ha
costruito questo trasporto per una via indiretta: ha fissato un processo che
rovina i dati e poi lo ha invertito. Ci chiediamo allora se il percorso si
possa scegliere direttamente, invece di ereditarlo dal modo in cui si è deciso
di rovinare le immagini.

La risposta è sì, e il metodo che lo permette si chiama **flow matching**. Fra
i percorsi possibili, [il più semplice, una retta fra il dato e il rumore, è
anche il più comodo da percorrere in pochi passi]{.pt-matita}, purché sia
chiaro che a essere dritto è il percorso di ciascun dato, e non il campo di
velocità che li muove tutti insieme.

## Invece di rovinare, trasportare

`````{tab} Elementare

Diffusione e trasporto differiscono per ciò che si sceglie.

Dal punto di vista della diffusione si decide come rovinare: si stabilisce
quanto rumore aggiungere e con quale ritmo, e tutto il resto ne discende. Il
percorso che i dati seguono per diventare rumore non si sceglie, perché lo
impone lo schedule del rumore.

[Dal punto di vista del trasporto, invece, si decide il percorso]{.pt-matita}.
Si stabilisce che questa fotografia deve trasformarsi in questo particolare
mucchio di rumore, e che ci arriverà passando per una certa strada. Fatta la
scelta, resta da imparare una sola cosa, un **campo di velocità**: in ogni
punto dello spazio e in ogni istante, il campo dice in quale direzione e con
quale velocità muoversi. Un esempio di campo di velocità è la carta dei venti
di un meteorologo, con una piccola freccia in ogni punto: chi si trova in quel
punto viene portato dove la freccia indica.

Le frecce portano dalla fotografia al rumore. Generare, allora, vuol dire
andare controvento. Si parte da un punto estratto a caso nel rumore, si guarda
la freccia che c'è in quel punto, ci si sposta di poco nella direzione opposta,
si guarda la freccia del punto nuovo, e così via fino alla fotografia. Dopo la
prima estrazione il caso non interviene più.

Il campo deve però rispettare una condizione, che riguarda la conservazione
della materia. Se i venti devono trasformare un mucchio di terra in un altro,
non possono creare terra dove non c'era né farla sparire: la terra che entra in
una regione deve provenire da un'altra regione, e quella che ne esce deve
arrivare in un'altra ancora. Detta così, la condizione sembra ovvia; scritta in
formule, diventa un'equazione precisa, che lega il campo di velocità alla
densità da spostare. Un trasporto è legittimo soltanto se la rispetta.

`````

`````{tab} Superiore

Definiamo **flusso** (*flow*) la famiglia di mappe
$\Phi_t:\mathbb{R}^D\to\mathbb{R}^D$ generata da un campo di velocità
$\mathbf{u}_t$ attraverso l'equazione differenziale ordinaria

$$
\frac{\mathrm{d}}{\mathrm{d}t}\Phi_t(\mathbf{x})
= \mathbf{u}_t\big(\Phi_t(\mathbf{x})\big),
\qquad \Phi_0 = \mathrm{id} .
$$

Il flusso trasporta la densità iniziale, e la famiglia di densità
$p_t := (\Phi_t)_{\#}p_0$ che ne risulta si chiama **percorso di probabilità**
(*probability path*). Campo e densità devono soddisfare una condizione di
consistenza, l’**equazione di continuità**

$$
\frac{\partial p_t}{\partial t}
+ \nabla\!\cdot\!\big(p_t\,\mathbf{u}_t\big) = 0 ,
$$

che esprime in forma locale la conservazione della massa: in ogni punto la
densità varia di quanto il flusso vi porta dentro, meno quanto ne porta fuori.
Una coppia $(p_t,\mathbf{u}_t)$ che soddisfa l'equazione si dice *compatibile*.

Rispetto al limite continuo la prospettiva si rovescia. Là si fissava una SDE
in avanti e se ne ricavava il campo che la inverte, un oggetto determinato da
$\mathbf{f}$, $g$ e dal punteggio; qui, al contrario, si fissa direttamente il
percorso $p_t$ che interpola fra $p_0 = p_{\text{dati}}$ e $p_1 =
p_{\text{prior}}$, e si cerca un $\mathbf{u}_t$ compatibile con esso.

Osserviamo che il campo compatibile non è unico: a un campo compatibile si può
sommare qualunque campo $\mathbf{w}$ con $\nabla\!\cdot\!(p_t\mathbf{w})=0$
senza cambiare l'evoluzione delle densità. Il flow matching ne sceglie uno, e a
parità di percorso gaussiano il campo che sceglie coincide con quello della
PF-ODE del limite continuo: lo mostra una relazione di una riga fra velocità e
punteggio, che fa da dizionario fra i due linguaggi. [Il rovesciamento di
prospettiva aggiunge quindi la libertà di scegliere il percorso, non un campo
diverso da percorrere]{.pt-matita}.

`````

## Il bersaglio che non si può calcolare, e il trucco che lo rende calcolabile

`````{tab} Elementare

Far imparare a una rete il campo dei venti incontra subito un ostacolo. Per
insegnarle qualcosa bisogna poterle dire che cosa avrebbe dovuto rispondere, ma
la velocità giusta in un punto dipende da tutti i viaggi che passano di lì.

Per un punto qualsiasi passano infinite fotografie diverse, ciascuna in viaggio
verso un rumore diverso e ciascuna con la propria velocità, e la velocità
giusta è la media di tutte queste velocità. Per calcolare questa media
bisognerebbe sommare su tutto l'archivio delle fotografie (in matematica,
calcolare un integrale), e farlo per ogni punto e per ogni istante.

Il trucco che risolve il problema era già all'opera, senza essere nominato,
nelle carte del ripasso con cui si addestra la rete di DDPM. Lì la rete non
vede mai il verso della salita: vede soltanto il disturbo scritto sul retro di
una carta alla volta, eppure è il verso della salita che impara. È uno dei
trucchi più usati in tutto il machine learning.

Applicato al campo dei venti, il trucco consiste nel chiedere alla rete non la
velocità media di tutti i viaggi che passano per un punto, ma la velocità di un
viaggio solo. Si prende una fotografia, si estrae a caso un rumore di arrivo e
si stabilisce che quei due sono gli estremi del viaggio. A quel punto la
velocità si scrive senza difficoltà, perché il viaggio lo abbiamo disegnato
noi.

Il metodo funziona grazie a un fatto sorprendente: [allenarsi sulla velocità
del singolo viaggio dà la stessa rete che si ottiene allenandosi sulla velocità
media]{.pt-matita}. Non si tratta di un'approssimazione: i due modi di dare il
voto (le due loss, nel linguaggio tecnico) assegnano il voto
migliore alla stessa rete. La ragione sta in una proprietà dell'errore
quadratico. Chi deve indovinare un numero estratto a caso, e viene giudicato
sul quadrato del suo errore, ottiene il risultato migliore dando sempre come
risposta la media di quel numero.

Prendiamo ad esempio il lancio di un dado, e misuriamo l'errore al quadrato.
Chi risponde sempre 3,5, che è la media delle facce del dado, ha un errore
medio di 2,92; chi risponde sempre 3 o sempre 4 arriva a 3,17, e chi risponde
sempre 1 a 9,17. Allo stesso modo, una rete allenata a indovinare le singole
velocità, poiché non può indovinarle tutte, finisce per dare come risposta la
loro media, cioè la velocità che serviva.

`````

`````{tab} Superiore

L'obiettivo più naturale sarebbe quello del flow matching vero e proprio,

$$
\mathcal{L}_{\text{FM}} = \mathbb{E}_{t,\;\mathbf{x}\sim p_t}
\Big[\big\lVert \mathbf{v}_\theta(\mathbf{x},t)
- \mathbf{u}_t(\mathbf{x})\big\rVert^2\Big],
$$

che però non si può usare, perché $\mathbf{u}_t$ è definito da una
marginalizzazione che non si sa calcolare. Si introduce allora una variabile di
condizionamento $\mathbf{z}$ (tipicamente il dato $\mathbf{x}_0$, oppure la
coppia $(\mathbf{x}_0,\mathbf{x}_1)$ degli estremi della traiettoria), scelta in
modo che il percorso e la velocità condizionati siano noti in forma chiusa, e
si minimizza l'obiettivo di **conditional flow matching**

$$
\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t,\;\mathbf{z},\;
\mathbf{x}\sim p_t(\cdot\mid\mathbf{z})}
\Big[\big\lVert \mathbf{v}_\theta(\mathbf{x},t)
- \mathbf{u}_t(\mathbf{x}\mid\mathbf{z})\big\rVert^2\Big] .
$$

Il teorema su cui si fonda il metodo {cite}`lipman2023flow` afferma che i due
obiettivi differiscono per una costante indipendente da $\theta$, per cui

$$
\nabla_\theta\mathcal{L}_{\text{FM}}
= \nabla_\theta\mathcal{L}_{\text{CFM}} ,
$$

e hanno quindi lo stesso minimizzatore, cioè la media condizionata

$$
\mathbf{u}_t(\mathbf{x})
= \mathbb{E}\big[\mathbf{u}_t(\mathbf{x}\mid\mathbf{z})
\;\big|\;\mathbf{x}_t=\mathbf{x}\big] .
$$

La dimostrazione si fa in due righe. Sviluppando i quadrati, i due obiettivi
hanno lo stesso termine in $\lVert\mathbf{v}_\theta\rVert^2$, perché
$p_t(\mathbf{x}) = \int p_t(\mathbf{x}\mid\mathbf{z})\,p(\mathbf{z})\,
\mathrm{d}\mathbf{z}$. Hanno anche lo stesso termine misto
$\langle\mathbf{v}_\theta,\cdot\rangle$, poiché il campo marginale è per
definizione $\mathbf{u}_t(\mathbf{x}) = \int
\mathbf{u}_t(\mathbf{x}\mid\mathbf{z})\,
p_t(\mathbf{x}\mid\mathbf{z})\,p(\mathbf{z})\,\mathrm{d}\mathbf{z}\,/\,
p_t(\mathbf{x})$, cioè la media condizionata scritta sopra. Infine,
differiscono soltanto nel termine in $\lVert\mathbf{u}\rVert^2$, che non
dipende da $\theta$. [La proprietà usata è una sola: il minimizzatore di
$\mathbb{E}[\lVert a - Y\rVert^2]$ rispetto ad $a$ è
$\mathbb{E}[Y]$]{.pt-matita}.

Perché l'obiettivo abbia senso serve però anche il primo teorema dello stesso
lavoro: se ogni campo condizionato genera il proprio percorso condizionato, il
campo marginale genera il percorso marginale $p_t$, nei punti in cui $p_t > 0$.
La struttura è quella del denoising score matching di Vincent, in cui il
bersaglio intrattabile (il punteggio della marginale) veniva sostituito dal
bersaglio banale (il rumore iniettato), con la stessa garanzia: si tratta dello
stesso teorema, applicato due volte.

`````

## Scegliere il percorso, e il più semplice è una retta

`````{tab} Elementare

Se siamo noi a scegliere il percorso, quale conviene prendere?

Il percorso imposto dalla diffusione è una curva, e non per capriccio: nasce dal
fatto che a ogni istante si mescola un po’ meno immagine con un po’ più rumore,
secondo un dosaggio che cambia continuamente. Se si disegna il viaggio di una
singola fotografia verso il suo rumore, ne esce una strada tortuosa.

Nessuno però obbliga a seguire quel percorso. Si può stabilire che il viaggio
avvenga in linea retta: al tempo zero c'è la fotografia, al tempo uno il
rumore, e quando il tempo è a metà c'è la miscela che sta a metà strada. Con
questa scelta la velocità del viaggio è costante e si scrive subito: è la
differenza fra il punto di arrivo e quello di partenza, la stessa in ogni
istante. Per una rete non c'è niente di più semplice da imparare.

Su questa idea si basa il **flusso rettificato** (*rectified flow*), la strada
adottata dai generatori di immagini più recenti.

C'è però un'insidia, ed è il punto su cui il metodo viene spiegato male più
spesso: [ogni singolo viaggio è una retta, ma il campo dei venti che ne risulta
non lo è]{.pt-matita}. In un punto per cui passano molti viaggi diretti in
posti diversi, la freccia indica la media delle loro velocità, e chi segue le
medie non percorre nessuna di quelle rette, ma una curva.

Andando dal rumore alle fotografie succede come in un incrocio affollato, in
cui ciascuno, invece di seguire la propria strada, segue la direzione media di
chi gli sta intorno. Se una parte della folla è diretta a sinistra e un'altra a
destra, la media delle loro direzioni punta dritta in mezzo, dove non è diretto
nessuno, e le correnti si separano soltanto vicino alla destinazione: la strada
che ne esce è una curva.

Il rimedio si chiama **raddrizzamento** (*reflow*). Si fa girare il modello una
volta e si guarda dove va a finire ciascun rumore di partenza: si ottengono
così delle coppie di rumore e immagine formate dal modello stesso, invece che a
caso. Se si ripete l'addestramento su queste coppie, i viaggi non si incrociano
quasi più e il campo dei venti si raddrizza. A quel punto basta un solo passo,
o due.

`````

`````{tab} Superiore

Un percorso condizionato gaussiano si scrive in generale

$$
p_t(\mathbf{x}\mid\mathbf{x}_0)
= \mathcal{N}\big(\mathbf{x};\;\alpha_t\mathbf{x}_0,\;
\sigma_t^2\mathbf{I}\big),
$$

che ha esattamente la stessa forma del nucleo di perturbazione del limite
continuo, con $\alpha_0=1,\sigma_0=0$ e, all'altro estremo,
$\alpha_1=0,\sigma_1=1$. Il percorso rettificato raggiunge tutti e due gli
estremi, mentre la diffusione parte dal dato ma arriva al rumore puro soltanto
al limite; lo scarto corrisponde al rapporto segnale-rumore terminale non
nullo, di cui la distillazione dovrà tenere conto. Le diverse scelte di
$(\alpha_t,\sigma_t)$ danno le varianti seguenti:

| percorso | $\alpha_t$ | $\sigma_t$ | velocità condizionata |
|---|---|---|---|
| diffusione (VP) | $\exp(-\tfrac12\int_0^t\beta)$ | $\sqrt{1-\alpha_t^2}$ | $\dot\alpha_t\mathbf{x}_0+\dot\sigma_t\boldsymbol{\epsilon}$ |
| rettificato | $1-t$ | $t$ | $\boldsymbol{\epsilon}-\mathbf{x}_0$ |

In particolare, nel caso rettificato l'interpolazione è
$\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\,\boldsymbol{\epsilon}$ e la velocità
condizionata è costante nel tempo.

Negli articoli originali il tempo scorre nel verso opposto: sia Lipman e
colleghi sia Liu e colleghi pongono il rumore in $t = 0$ e i dati in $t = 1$, e
la velocità diventa la differenza fra dati e rumore. Il verso adottato qui è
quello della diffusione e di Stable Diffusion 3 {cite}`esser2024scaling`: il
campo punta verso il rumore, e per generare si integra l'equazione
all'indietro, da $t = 1$ a $t = 0$.

Nello stesso anno dei due articoli l'idea compare anche con il nome di
*interpolante stocastico* {cite}`albergo2023building`, e le tre formulazioni
coincidono sul percorso lineare (quella di Lipman e colleghi nel limite in cui
la varianza minima si annulla).

Poiché la velocità è costante, l'obiettivo diventa

$$
\mathcal{L} = \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol{\epsilon}}
\Big[\big\lVert \mathbf{v}_\theta\big((1-t)\mathbf{x}_0
+ t\boldsymbol{\epsilon},\,t\big)
- (\boldsymbol{\epsilon}-\mathbf{x}_0)\big\rVert^2\Big],
$$

che in codice richiede tre righe {cite}`liu2023rectified`. L'accoppiamento di
partenza è quello indipendente, $(\mathbf{x}_0,\boldsymbol{\epsilon}) \sim
p_{\text{dati}} \otimes \mathcal{N}(\mathbf{0},\mathbf{I})$, in cui ogni dato
può essere associato a qualunque rumore.

[La rettilineità è condizionata, non marginale]{.pt-matita}. Il campo marginale
$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon}-\mathbf{x}_0\mid
\mathbf{x}_t=\mathbf{x}]$ è una media su tutti gli accoppiamenti compatibili, e
le sue traiettorie sono curve anche quando ogni traiettoria condizionata è una
retta. Le presentazioni divulgative del metodo sbagliano più spesso su questo
punto.

Il **reflow** rimedia con un procedimento iterativo. Dal modello addestrato si
ricava l'accoppiamento deterministico $(\boldsymbol{\epsilon},
\Phi(\boldsymbol{\epsilon}))$ indotto dalla ODE, e si riaddestra il modello su
queste coppie invece che su accoppiamenti indipendenti. Poiché l'accoppiamento
indotto non fa incrociare le traiettorie, il nuovo campo marginale è più vicino
a quello condizionato; ripetendo il procedimento, le traiettorie si raddrizzano
e il numero di passi necessari diminuisce drasticamente.

Quanto le traiettorie siano dritte si misura con la **rettilineità**
(*straightness*) $S(Z) = \int_0^1 \mathbb{E}\lVert (Z_1 - Z_0) -
\dot{Z}_t\rVert^2\, \mathrm{d}t$, dove $Z_t$ è la traiettoria percorsa seguendo
il campo; $S(Z)$ è nulla se e solo se le traiettorie sono rette percorse a
velocità costante. Liu e colleghi dimostrano che, su $K$ iterazioni di reflow,
la migliore soddisfa $\min_{k\le K} S(Z^k) \le \mathbb{E}\lVert X_1 -
X_0\rVert^2 / K$. Per la migliore iterazione, quindi, lo scostamento dalle
rette scende come $1/K$, ma non è garantito che scenda a ogni iterazione.

Il reflow ha però dei limiti: ogni iterazione richiede di generare un insieme
di coppie con il modello corrente, e l'accuratezza peggiora leggermente a ogni
iterazione, perché l'errore di stima si accumula. Per questo il numero di
iterazioni si tiene basso.

L'alternativa che evita il secondo addestramento consiste nell'accoppiare dato
e rumore già all'interno di ogni minibatch, risolvendo su di esso un piccolo
problema discreto di trasporto ottimo. L'accoppiamento così ottenuto si
avvicina a quello ideale, al costo di risolvere un assegnamento per ogni
minibatch {cite}`tong2024improving`.

Sulla parentela con il trasporto ottimo serve cautela, perché il nome trae in
inganno: Lipman e colleghi chiamano *percorso di trasporto ottimo* (*OT path*)
il loro percorso lineare, ma è ottimo soltanto il trasporto condizionato, fra
il rumore e un dato solo, e non quello del campo marginale, come avvertono gli
stessi autori. Un accoppiamento che non fa incrociare le traiettorie è
monotono, e in una dimensione la mappa monotona è effettivamente la soluzione
del problema di Monge con costo quadratico. In dimensione maggiore di uno la
monotonia non basta: il reflow non fa crescere il costo di trasporto da
un'iterazione all'altra, ma il suo limite non è in generale la mappa ottima.
Nessuno di questi metodi, così com'è, risolve il problema di Monge.

`````

Il vantaggio delle traiettorie rette si misura senza addestrare niente. Sui
dati della prova sul limite continuo, che possono valere soltanto $-1{,}5$ o
$+1{,}5$ (le due *mode*), il campo di velocità esatto si scrive a mano, sia per
il percorso rettificato sia per quello della diffusione.

```python
import numpy as np

MODI = np.array([-1.5, 1.5])
T_MIN = 1e-3

# --- percorso rettificato: x_t = (1-t) x0 + t eps, quindi x_t|x0 ha
#     media (1-t) x0 e deviazione t
def x0_atteso(x, t):
    d = x[:, None] - (1 - t) * MODI[None, :]
    w = np.exp(-0.5 * (d / t)**2)
    w /= w.sum(axis=1, keepdims=True)
    return (w * MODI[None, :]).sum(axis=1)

def velocita_retta(x, t):
    return (x - x0_atteso(x, t)) / t

# --- percorso della diffusione (VP), cioe' il campo della PF-ODE
B_MIN, B_MAX = 0.1, 20.0
beta = lambda t: B_MIN + t * (B_MAX - B_MIN)
alpha = lambda t: np.exp(-0.5 * (B_MIN * t + 0.5 * (B_MAX - B_MIN) * t**2))
sigma = lambda t: np.sqrt(1 - alpha(t)**2)

def velocita_diffusione(x, t):
    a, s = alpha(t), sigma(t)
    d = x[:, None] - a * MODI[None, :]
    w = np.exp(-0.5 * (d / s)**2)
    w /= w.sum(axis=1, keepdims=True)
    punteggio = -(w * d).sum(axis=1) / s**2
    return -0.5 * beta(t) * (x + punteggio)

rng = np.random.default_rng(0)
rumore = rng.normal(size=4000)

def integra(campo, passi):
    ts = np.linspace(1.0, T_MIN, passi + 1)
    x = rumore.copy()
    for k in range(passi):
        x = x + (ts[k + 1] - ts[k]) * campo(x, ts[k])
    return x

errore = lambda x: float(np.abs(np.abs(x) - 1.5).mean())

print("passi   retta    diffusione")
for passi in (1, 2, 4, 8, 16, 64, 256):
    print(f"{passi:5d}   {errore(integra(velocita_retta, passi)):.4f}   "
          f"{errore(integra(velocita_diffusione, passi)):.4f}")
# -> passi   retta    diffusione
# ->     1   1.4992   0.8112
# ->     2   0.4845   0.7442
# ->     4   0.0227   0.4300
# ->     8   0.0020   0.1204
# ->    16   0.0017   0.0343
# ->    64   0.0016   0.0135
# ->   256   0.0015   0.0104

# dove si fermerebbe anche un integratore esatto: i dati veri, portati a T_MIN
r = np.random.default_rng(1)
x0, e = r.choice(MODI, size=2_000_000), r.normal(size=2_000_000)
print(f"esatto  {errore((1 - T_MIN) * x0 + T_MIN * e):.4f}   "
      f"{errore(alpha(T_MIN) * x0 + sigma(T_MIN) * e):.4f}")
# -> esatto  0.0016   0.0084
```

La tabella stampata dà due indicazioni.

La prima è quella attesa: con il percorso rettificato bastano otto passi per
arrivare più vicino ai dati di quanto il percorso della diffusione arrivi con
duecentocinquantasei.

Le ultime righe della tabella, però, vanno lette con una riserva. La prova si
ferma a un millesimo dalla fine, non a zero, e in quell'istante resta un
residuo che nessun numero di passi può togliere. Sulla retta il dato è ancora
ridotto di un millesimo e coperto da un rumore con deviazione standard di un
millesimo; sulla diffusione la deviazione standard del rumore è
$0{,}0105$. L'ultima riga stampata misura questo residuo: porta i dati veri a
quell'istante senza fare nessun passo, e dà $0{,}0016$ per la retta e
$0{,}0084$ per la diffusione. La retta, con duecentocinquantasei passi, è già a
quel livello, mentre dello $0{,}0104$ della diffusione la maggior parte è
dovuta al residuo e non all'errore dei passi. Il divario vero fra i due
percorsi si legge quindi nelle righe a quattro e a otto passi, dove la retta
sbaglia quasi venti volte meno nella prima e sessanta volte meno nella seconda.

La seconda indicazione è che con un passo solo il percorso rettificato fa
peggio della diffusione, e finisce a metà strada fra $-1{,}5$ e $+1{,}5$. È la
conferma numerica dell'insidia del flusso rettificato: al tempo uno il campo di
velocità, che è una media, punta in direzione opposta alla media dei dati, e
percorso all'indietro porta proprio lì, perché in quell'istante il dato di
partenza è del tutto dimenticato e le due mode hanno lo stesso peso. Ogni
traiettoria condizionata è una retta, ma il campo che le media non lo è, e un
passo solo basta a mostrarlo.

Per verificare che il problema sia l'incrocio delle traiettorie si guarda dove
finisce ciascun punto di partenza.

```python
griglia = np.array([-3.0, -1.5, -0.15, 0.15, 1.5, 3.0])
arrivo = griglia.copy()
ts = np.linspace(1.0, T_MIN, 401)
for k in range(400):
    arrivo = arrivo + (ts[k + 1] - ts[k]) * velocita_retta(arrivo, ts[k])
print(np.round(arrivo, 4))            # -> [-1.5013 -1.4996 -1.4973  1.4973  1.4996  1.5013]
print(bool(np.all(np.diff(arrivo) > 0)))          # la mappa e' monotona -> True
```

La mappa indotta dal campo è monotona: un punto che parte più a destra arriva
più a destra, e le traiettorie non si scavalcano mai. Ogni punto arriva su una
delle due mode, tranne lo zero, dove le due mode si equivalgono e la velocità è
nulla: è il confine fra i punti che finiscono in $-1{,}5$ e quelli che
finiscono in $+1{,}5$, un punto solo su tutto l'asse.

Il raddrizzamento sfrutta questa monotonia. In una dimensione ne segue che la
mappa che si ottiene coincide con quella del trasporto ottimo, cioè con la
mappa che sposterebbe la terra di Monge con la minima fatica; in più
dimensioni questo accade solo in casi particolari, come quello gaussiano.

## La stessa cosa vista da due parti

`````{tab} Elementare

Negli articoli i due punti di vista sembrano appartenere a due mondi diversi.

In realtà li separa ben poco. [Un percorso di diffusione è un caso particolare
di percorso di trasporto]{.pt-matita}: è quello che si ottiene mescolando
immagine e rumore secondo un certo dosaggio. Il campo di velocità che lo
realizza si ricava con una formula dal punteggio, cioè dal verso della salita,
e dal campo si risale allo stesso modo al punteggio. Per questo una rete
addestrata in un modo si può usare nell'altro, purché se ne riscriva l'uscita.

Restano tre differenze, tutte di ordine pratico, ed è per queste che il
vocabolario nuovo si è imposto. La prima è che, potendo scegliere il percorso,
si sceglie quello che richiede meno passi, cioè quello dritto (anche se, per
arrivare davvero in pochi passi, bisogna poi raddrizzare il campo). La
seconda è che il flow matching non richiede che il punto di arrivo sia rumore
gaussiano: permette quindi di andare da una distribuzione qualsiasi a un'altra
qualsiasi, ad esempio da fotografie diurne a fotografie notturne, senza
passare dal rumore. La terza è che le formule sono più corte, e con formule più
corte si commettono meno errori.

`````

`````{tab} Superiore

Il dizionario fra i due linguaggi si scrive in una riga. Dato un percorso
gaussiano $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$,
il campo di velocità marginale e il punteggio sono legati da

$$
\mathbf{u}_t(\mathbf{x}) =
\frac{\dot\alpha_t}{\alpha_t}\,\mathbf{x}
+ \left(\frac{\dot\alpha_t}{\alpha_t}\sigma_t^2
- \dot\sigma_t\sigma_t\right)
\nabla_{\mathbf{x}}\log p_t(\mathbf{x}) ,
$$

e la relazione si può invertire. [Le due formulazioni descrivono quindi la
stessa famiglia di modelli in due parametrizzazioni]{.pt-matita}, e la
differenza fra le loss si riduce ancora una volta a un peso $w(t)$. La
relazione ha però $\alpha_t$ a denominatore. Per il percorso rettificato i suoi
coefficienti divergono per $t \to 1$, dove il dato è dimenticato del tutto: lì
diventa mal condizionata la conversione attraverso il punteggio, mentre il
campo $\mathbf{u}_t =
\mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t]$ resta
limitato.

Le differenze che restano sono tre, operative e sostanziali:

- Libertà nel percorso. La coppia $(\alpha_t,\sigma_t)$ diventa una scelta di
  progetto invece che una conseguenza dello schedule del rumore, e di solito si
  sceglie un percorso le cui traiettorie condizionate sono rette (quelle
  marginali, in generale, restano curve).
- Estremi arbitrari. Il conditional flow matching non richiede
  $p_1=\mathcal{N}(\mathbf{0},\mathbf{I})$: basta saper campionare da entrambe
  le distribuzioni agli estremi e disporre di un accoppiamento. Ne derivano la
  traduzione fra domini e i ponti fra distribuzioni, che nella formulazione a
  SDE richiedevano costruzioni ad hoc.
- Semplicità della loss. Una volta scelto il percorso, che prende il posto dello
  schedule del rumore, resta un solo campo da stimare con una regressione.
  Va fissato anche un peso, cioè la distribuzione $\pi(t)$ da cui si estrae
  $t$, perché cambiarla equivale a pesare diversamente la loss. La
  distribuzione uniforme assegna lo stesso peso a tutti i tempi, ma i tempi
  intermedi sono i più difficili da predire, e Stable Diffusion 3 li privilegia
  con una distribuzione logit-normale {cite}`esser2024scaling`.

Sono queste tre ragioni, e non un vantaggio teorico, ad aver portato le
architetture di punta (Stable Diffusion 3 e i modelli della sua generazione)
alla formulazione rettificata, come racconta la {doc}`sezione sui Diffusion
Transformer </ModelliDiffusione/diffusion-transformer>`.

`````

Chi apre il codice di una libreria trova i due vocabolari nello stesso file.
«Schedule del rumore» e «percorso di probabilità» indicano la stessa scelta.
«Predire il rumore» e «predire la velocità» sono due uscite della stessa rete,
convertibili l'una nell'altra. Sul percorso rettificato, un campionatore
chiamato *flow matching Euler* e uno chiamato *DDIM* eseguono lo stesso passo,
se il secondo è usato nella versione deterministica e con le due uscite
ricavate dalla stessa predizione. Per entrambi l'aggiornamento esatto è la
formula $\mathbf{x}_s = \mathbf{x}_t + (s-t)\,\hat{\mathbf{v}}$ lungo la
retta. Sapere che i due vocabolari
descrivono gli stessi oggetti evita di cercare differenze dove ci sono soltanto
nomi diversi.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Nel flow matching il percorso fra i dati e il rumore si sceglie, invece di
  ereditarlo dal modo in cui si è deciso di rovinare le immagini. La rete
  impara un campo di venti, che in ogni punto e in ogni istante dice in quale
  direzione si va verso il rumore e con quale velocità: per generare si va
  controvento.
- La velocità giusta in un punto è la media di tutti i viaggi che vi passano,
  e quella media non si sa calcolare. Il trucco è chiedere alla rete la
  velocità di un solo viaggio, che si scrive subito perché il viaggio lo
  abbiamo disegnato noi. Allenarsi così porta alla stessa rete, perché chi
  deve indovinare un numero estratto a caso, ed è giudicato sul quadrato
  dell'errore, ottiene il risultato migliore rispondendo con la media.
- Il percorso più semplice è la retta, e la sua velocità è costante: è la
  differenza fra arrivo e partenza. Con quattro passi la retta sbaglia quasi
  venti volte meno del percorso della diffusione, con otto sessanta volte meno.
- La retta, però, è quella del singolo viaggio: il campo che ne risulta,
  essendo una media, curva ancora. Nella prova con i dati che valgono soltanto
  $-1{,}5$ o $+1{,}5$, un passo solo finisce a metà strada fra i due valori. Il
  rimedio è il raddrizzamento: si guarda dove il modello porta ciascun punto di
  partenza, e si riaddestra su quelle coppie.
- Diffusione e flow matching sono la stessa famiglia di modelli in due
  linguaggi. Il secondo aggiunge tre vantaggi pratici: la libertà di scegliere
  il percorso, la possibilità di andare da una distribuzione qualsiasi a
  un'altra qualsiasi, e formule più corte.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un flusso è generato da $\dot\Phi_t = \mathbf{u}_t(\Phi_t)$, e la coppia
  $(p_t,\mathbf{u}_t)$ deve soddisfare l’equazione di continuità $\partial_t
  p_t + \nabla\!\cdot\!(p_t\mathbf{u}_t)=0$. Il campo compatibile con un dato
  $p_t$ non è unico; sui percorsi gaussiani il campo scelto dal flow matching
  coincide con quello della PF-ODE.
- $\mathcal{L}_{\text{FM}}$ è intrattabile; $\mathcal{L}_{\text{CFM}}$, che
  stima per regressione la velocità condizionata, ha lo stesso gradiente e lo
  stesso minimizzatore, $\mathbb{E}[\mathbf{u}_t(\mathbf{x}\mid\mathbf{z})\mid
  \mathbf{x}_t]$. È il teorema del denoising score matching, applicato di
  nuovo.
- Percorso rettificato: $\alpha_t=1-t$, $\sigma_t=t$, velocità condizionata
  $\boldsymbol{\epsilon}-\mathbf{x}_0$, costante nel tempo. La rettilineità è
  condizionata: il campo marginale è una media, e le sue traiettorie curvano
  ancora. Il reflow riaddestra sull'accoppiamento indotto dalla ODE e
  raddrizza le traiettorie (la migliore di $K$ iterazioni ha rettilineità
  $O(1/K)$), ma richiede di generare le coppie e degrada leggermente
  l'accuratezza; l'accoppiamento per minibatch basato sul trasporto ottimo
  evita il secondo addestramento.
- Il legame con il punteggio è
  $\mathbf{u}_t = \frac{\dot\alpha_t}{\alpha_t}\mathbf{x} +
  (\frac{\dot\alpha_t}{\alpha_t}\sigma_t^2 - \dot\sigma_t\sigma_t)
  \nabla\log p_t$, quindi le due formulazioni differiscono per una
  riparametrizzazione e un peso.
- Né il flow matching né il reflow, così come sono, risolvono il problema
  del trasporto ottimo. La monotonia basta a dare la soluzione di Monge solo
  in dimensione uno; in dimensione maggiore il reflow non fa crescere il
  costo di trasporto, ma in generale non converge alla mappa ottima.
```
`````

Con il flow matching il percorso è diventato una scelta di progetto, e la
scelta migliore accorcia il viaggio. Il viaggio, però, va comunque percorso, e
ogni passo richiede una valutazione della rete su tutti i numeri dell'immagine:
per una fotografia a colori di $512\times512$ pixel sono 786.432. Il primo modo
di alleggerire questo lavoro non tocca la strada, ma lo spazio in cui si
viaggia, ed è quello che ha portato la diffusione sui computer di casa. Ad
accorciare la strada penseranno poi i {doc}`campionatori veloci
</ModelliDiffusione/campionatori-veloci>`, con due secoli di analisi numerica
alle spalle.
