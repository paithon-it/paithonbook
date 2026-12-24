---
titolo_ricerca: "VQ-VAE e spazio latente: un latente fatto di simboli"
descrizione: "Come si usa uno spazio latente: un peso sul costo di descrizione,
  i latenti fatti di simboli del VQ-VAE e quattro modelli riletti alla luce del
  capitolo."
---
# Il latente che si usa

Con uno spazio latente ben costruito si può compiere un’operazione che sembra
un gioco di prestigio. Si prende il codice di un’immagine, si cambia uno solo
dei suoi numeri e lo si fa decodificare: l’immagine che si ottiene è quella di
partenza con un solo elemento diverso, ad esempio la stessa faccia con più
luce, girata di lato, oppure con gli occhiali.

Quando l’operazione riesce, il risultato è notevole, perché vuol dire che
l’encoder ha scoperto, senza che nessuno glielo chiedesse, di quali elementi
sono fatte le immagini. Ne nascono due domande: si può *chiedere* all’encoder
di farlo? E se glielo si chiede, che cosa si perde in cambio?

## Un peso sul costo di descrizione

Il VAE (l’autoencoder variazionale della {doc}`sezione
sull’ELBO </ModelliLatenti/il-salto-probabilistico>`) si addestra su una
perdita composta da due termini: quanto male si ricostruisce il dato, e quanto
costa descriverlo nel codice, cioè il costo di descrizione. Viene naturale
provare a cambiare il peso di uno dei due termini, ed è ciò che fecero Irina
Higgins e colleghi nel 2017 {cite}`higgins2017beta`, moltiplicando il costo di
descrizione per un coefficiente $\beta > 0$. Il modello che si ottiene si
chiama **$\beta$-VAE**: con $\beta = 1$ coincide con il VAE ordinario, con
$\beta > 1$ il costo di descrizione pesa di più, con $\beta < 1$ pesa di meno.

`````{tab} Elementare

Sul costo della scheda si può montare una manopola, e girandola si chiede
all’archivista di essere ancora più sintetico. Con la manopola su uno
l’archivista lavora come prima; su due gli si dice che ogni riga scritta costa
il doppio; su quattro, il quadruplo. Per lui un limite e un prezzo sono due
modi di dare lo stesso ordine. Ad esempio, invece di scrivere nel contratto
«non più di tre righe», si alza il prezzo della riga finché l’archivista ne
scrive soltanto tre: la manopola regola quel prezzo.

L’idea è che un archivista sotto pressione sia costretto a mettere ordine. Se
le righe costano care, gli conviene usarle bene: una riga sola per la luce, una
sola per l’inclinazione, invece di spargere un po’ di ogni cosa su tutte le
righe.

L’archivista obbedisce in un modo sorprendente: invece di accorciare soltanto le
righe, ne spegne alcune del tutto. Lascia cadere quelle che gli sono meno utili
e si concentra su quelle che restano. Fin qui fa ciò che gli è stato chiesto.

Oltre un certo punto, però, il suo comportamento si rovescia, come già
succedeva con l’ELBO. Se scrivere costa troppo, all’archivista non conviene più
essere sintetico: gli conviene smettere di scrivere. Cadono prima le righe che
servivano meno, poi quelle che servivano un po’, e alla fine l’archivista
consegna schede vuote. A quel punto il copista dipinge sempre lo stesso quadro,
la media di tutti quelli che ha visto, e cambiare i numeri della scheda non
modifica più il quadro, perché la scheda non contiene più niente.

A volte la manopola esiste già, sotto un altro nome. Certe pagelle dicono al
copista «su ogni pixel tollero un errore di tanto». Più è grande la tolleranza,
meno conta ricostruire bene e più pesa, al confronto, il costo della scheda:
quel «tanto» fa quindi lo stesso lavoro della manopola. Questo vale finché è
chi addestra a scegliere la tolleranza; se la si lascia scegliere al copista, la
manopola sparisce.

La pagella delle nostre cifre, invece, giudica ogni pixel come una scommessa
fra bianco e nero, e non ha nessuna tolleranza da regolare. Qui la manopola va
aggiunta a mano, e adesso la giriamo su quattro tacche.

`````

`````{tab} Superiore

Il $\beta$-VAE {cite}`higgins2017beta` sostituisce l’ELBO con

$$
\mathcal{E}^{\beta}_{\theta,\phi}(\mathbf{x}) =
\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}
\big[\log p_\theta(\mathbf{x} \mid \mathbf{z})\big]
\;-\; \beta \, D_{\mathrm{KL}}\!\big(q_\phi(\mathbf{z} \mid \mathbf{x})
\,\|\, p(\mathbf{z})\big),
$$

dove $\beta > 0$ è il peso del costo di descrizione, e con $\beta = 1$ si
ritrova l’ELBO. Gli autori ricavano questo obiettivo come lagrangiana di un
problema vincolato, «massimizza la ricostruzione con $D_{\mathrm{KL}} \le
\varepsilon$», in cui $\varepsilon$ è il limite imposto al costo di descrizione
e $\beta$ è il moltiplicatore di Lagrange associato. In questa lettura $\beta$
misura il valore marginale del vincolo: dice di quanto migliorerebbe la
ricostruzione se al costo di descrizione si concedesse un nat in più.

Due osservazioni tolgono a questo parametro l’apparenza di un artificio. La
prima è che $\beta$ era già presente, nascosto nella scelta della
verosimiglianza. Consideriamo un decoder gaussiano il cui rumore ha varianza
$\sigma^2$ fissata (il $\sigma^2$ del rumore, da non confondere con la
varianza della posterior approssimata, prodotta dall’encoder).
Il termine di ricostruzione porta allora davanti a sé un fattore
$1/(2\sigma^2)$. Moltiplicando l’obiettivo per
$2\sigma^2$, che è positivo e quindi non sposta l’ottimo, si ottiene $-\lVert
\mathbf{x} - f_\theta(\mathbf{z}) \rVert^2 - 2\sigma^2 D_{\mathrm{KL}}$, cioè
l’obiettivo del $\beta$-VAE con $\beta = 2\sigma^2$, quando la sua
ricostruzione è scritta come somma dei quadrati degli scarti.

Il valore numerico dipende da questa convenzione: con
$-\tfrac{1}{2}\lVert\cdot\rVert^2$ si otterrebbe $\sigma^2$, e con la media sui
pixel invece della somma $2\sigma^2/D$. Resta invece invariante il fatto che
$\beta$ e la varianza del rumore regolano lo stesso compromesso. L’equivalenza
ha però due limiti, e il secondo riguarda il nostro esperimento. Se $\sigma^2$
viene appreso invece che fissato, il termine additivo
$-\tfrac{D}{2}\log(2\pi\sigma^2)$ non è più una costante, e quel grado di
libertà sparisce. Inoltre il nostro decoder non è gaussiano ma di Bernoulli, e
non ha alcun $\sigma^2$ da regolare. Nell’esperimento sulle cifre, perciò,
$\beta$ è un parametro a tutti gli effetti, e non è assorbito da
nessun’altra grandezza.

La seconda osservazione riguarda il meccanismo. L’effetto atteso è che le
componenti latenti si specializzino, e ciò dovrebbe avvenire attraverso la
pressione a spegnerne alcune. Una componente con $D_{\mathrm{KL}}$ vicina a
zero è una componente che l’encoder ha rinunciato a usare, e in cui $q_\phi(z_j
\mid \mathbf{x}) \approx p(z_j)$. È il collasso della posterior descritto per
l’ELBO, che qui non compare come un guasto ma come uno strumento di selezione.
Nel caso lineare-gaussiano la soglia si scrive in forma esplicita: con
$\sigma^2$ fissato, una componente si spegne quando il suo autovalore non
supera $\sigma^2$ {cite}`tipping1999probabilistic`. Poiché $\beta$ corrisponde
a $2\sigma^2$, alzare $\beta$ spegne le componenti a partire dalla più debole.
A decidere fra lo strumento e il guasto è il valore di $\beta$, e l’esperimento
con quattro valori del peso misura dove passa il confine.

`````

```python
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits

# un thread solo: i numeri stampati non dipendono da quanti nuclei ha la
# macchina. Su un altro processore, pero', qualche cifra puo' cambiare
torch.set_num_threads(1)
X = torch.tensor(load_digits().data / 16.0, dtype=torch.float32)
LATENTE = 8


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.tronco = nn.Sequential(nn.Linear(64, 48), nn.ReLU())
        self.testa = nn.Linear(48, 2 * LATENTE)
        self.decoder = nn.Sequential(nn.Linear(LATENTE, 48), nn.ReLU(),
                                     nn.Linear(48, 64))

    def codifica(self, x):
        return self.testa(self.tronco(x)).chunk(2, dim=1)


def addestra(beta):
    """Lo stesso VAE della sezione scorsa, col costo di descrizione pesato."""
    torch.manual_seed(0)
    vae = VAE()
    opt = torch.optim.Adam(vae.parameters(), lr=3e-3)
    for passo in range(4000):
        media, log_var = vae.codifica(X)
        z = media + torch.exp(0.5 * log_var) * torch.randn_like(media)
        ricostruzione = F.binary_cross_entropy_with_logits(
            vae.decoder(z), X, reduction="sum") / len(X)
        # il costo tenuto separato riga per riga, per poterlo poi leggere
        costo = (-0.5 * (1 + log_var - media ** 2 - log_var.exp())).mean(0)
        perdita = ricostruzione + beta * costo.sum()
        opt.zero_grad()
        perdita.backward()
        opt.step()
    return vae, ricostruzione.item(), costo.detach()


print(f"{'beta':>5} {'ricostruzione':>14} {'costo':>7} {'righe usate':>12}   nat per riga")
reti = {}
for beta in (0.5, 1, 2, 4):
    reti[beta], ricostruzione, costo = addestra(beta)
    print(f"{beta:>5} {ricostruzione:>14.1f} {costo.sum():>7.2f} "
          f"{(costo > 0.05).sum().item():>9}/{LATENTE}   "
          + " ".join(f"{v:.2f}" for v in costo.sort(descending=True).values))
```

```text
 beta  ricostruzione   costo  righe usate   nat per riga
  0.5           18.6    6.03         6/8   1.41 1.40 1.19 0.94 0.70 0.39 0.00 0.00
    1           20.2    3.59         4/8   1.05 1.03 0.89 0.63 0.00 0.00 0.00 0.00
    2           23.6    1.41         3/8   0.51 0.47 0.43 0.00 0.00 0.00 0.00 0.00
    4           27.1    0.00         0/8   0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00
```

Dalla tabella si ricavano tre fatti. Il primo è che il compromesso va sempre
nello stesso verso: al crescere di $\beta$ il costo di descrizione scende e
quello di ricostruzione sale, da 18,6 nat a 27,1. È ciò che si prevede per un
problema vincolato come quello da cui nasce il $\beta$-VAE: ogni valore di
$\beta$ sceglie un punto diverso della stessa frontiera fra ricostruzione e
costo, nessuno di quei punti è «giusto» in assoluto, e dove fermarsi dipende da
ciò che serve.

Il secondo è che le righe del codice si spengono, e non sempre una alla volta:
passando da $\beta = 0{,}5$ a $\beta = 1$ se ne spengono due, da 1 a 2 una, da
2 a 4 le ultime tre insieme. Già a $\beta = 1$, cioè con il VAE ordinario,
quattro delle otto righe portano zero nat: la rete ha scelto di usarne soltanto
quattro. Chiamiamo **dimensione effettiva** del latente il numero di componenti
attive, cioè di quelle con un costo di descrizione sopra zero. A sceglierla è
l’ottimizzazione, in funzione di $\beta$, e non chi dichiara `LATENTE = 8`; in
pratica si dichiara un latente abbondante e si contano le righe usate. (Ogni
valore del peso è un solo addestramento, con un seme fisso: con un altro seme
le cifre si spostano di poco e una riga debole può accendersi o spegnersi,
mentre la discesa al crescere di $\beta$ resta.)

Il terzo è che a $\beta = 4$ l’encoder ha smesso di codificare, e il costo è
zero su tutte le righe. È il collasso della posterior, che questa volta non è
arrivato per caso: lo abbiamo provocato noi, alzando $\beta$.

Un termine di paragone viene dalla {doc}`sezione su comprimere e
ricostruire </ModelliLatenti/comprimere-e-ricostruire>`. La ricostruzione a
$\beta = 4$ vale 27,1 nat, lo stesso costo di chi non guarda la cifra e
dichiara per ogni pixel il grigio medio di tutte le cifre: un VAE collassato
ricostruisce esattamente come chi non ha nessun modello. I due numeri non sono
uguali per caso. Con il codice vuoto il decoder non può fare altro che produrre
sempre la stessa immagine, e l’immagine che gli conviene produrre è la media.
La prova del collasso resta però la colonna del costo, che in
quell’addestramento vale zero su tutte e otto le righe; il 27,1 è una conferma
indipendente, che arriva dall’esterno.

Per vedere che cosa governa il codice con pesi diversi si fa variare una
sola componente, tenendo ferme le altre, e si decodifica ogni variante:
l’operazione si chiama **traversata del latente** (*latent traversal*).

```python
LIVELLI = " .:-=+*#%"


def affianca(*immagini):
    griglie = [(im.reshape(8, 8) * 8).round().long().clamp(0, 8) for im in immagini]
    return "\n".join("   ".join("".join(LIVELLI[i] for i in g[r]) for g in griglie)
                     for r in range(8))


for beta in (1, 4):
    with torch.no_grad():
        vae = reti[beta]
        media, log_var = vae.codifica(X)
        costo = (-0.5 * (1 + log_var - media ** 2 - log_var.exp())).mean(0)
        riga = int(costo.argmax())
        # a beta = 4 il costo e' zero su tutte, quindi argmax sceglie fra pareggi
        quale = "la piu' carica" if costo[riga] > 0.05 else "una qualunque"
        varianti = media[:1].repeat(5, 1)          # la scheda della prima cifra
        varianti[:, riga] = torch.linspace(-2.5, 2.5, 5)
        print(f"\nbeta = {beta}: la riga {riga}, {quale}, "
              f"portata da -2,5 a +2,5")
        print(affianca(*torch.sigmoid(vae.decoder(varianti))))
```

```text
beta = 1: la riga 5, la piu' carica, portata da -2,5 a +2,5
  -#+.       -**-       -**+:      =##*-      +##+.
  ##**      .#*+*.     .#*=*-     .++=#=     .+=**.
 :%:.#:     :#:.+:     :#::+:      -.-#.      ..+*.
 -*  ==     :*. =-     .*+#+.      .=*+.       -#*:
 -*  -=     -+. +-      :-++.      .*#=.      .+#=.
 -%  +-     :* .*:      ..=+.      .+*-       .+-.
 .#+*#.      *=+*       -=*=       :+=.       :*-
  :##:       -#*:       -#+.       =#:        *+.

beta = 4: la riga 2, una qualunque, portata da -2,5 a +2,5
  -**-.      -**-.      -**-.      -**-.      -**-.
 .+*+=.     .+*+=.     .+*+=.     .+*+=.     .+*+=.
 .+-==.     .+-==.     .+-==.     .+===.     .+===.
 .+=+=.     .+=+=.     .+=+=.     .+=+=.     .+=+=.
 .=++=.     .=++=.     .=++=.     .=++=.     .=++=.
 .-===:     .-===:     .-===:     .-===:     .====:
  =++=:      =++=:      =++=:      =++=:      =++=:
  -**-.      -**-.      -**-.      -**-.      -**-.
```

Con $\beta = 4$ le cinque immagini sono di fatto la stessa immagine: fra la
prima e l’ultima ci sono due soli caratteri di differenza, uno nella terza riga
e uno nella sesta, che a occhio non si notano. Il codice non governa più
niente.

Con $\beta = 1$, invece, il codice governa qualcosa. A sinistra c’è uno zero,
con il buco aperto in mezzo; procedendo verso destra il buco si chiude, la
figura si stringe e si sposta di lato, e l’ultima immagine non è più uno zero,
né si riesce a dire quale cifra sia. Sono cambiati insieme più attributi: la
forma del tratto, la posizione e l’identità della cifra. Quella componente del
codice è quindi una direzione che li mescola, e nessuna etichetta come «lo
spessore» o «l’inclinazione» basta a descriverla. Succede quasi sempre così.

Chiamiamo **fattori** le caratteristiche di cui un dato è composto e che si
vorrebbero tenere separate: per un volto, ad esempio, la luce, l’inclinazione
della testa, l’espressione. La parola viene dall’analisi fattoriale di
Spearman e indica le cause che concorrono a un effetto, da non confondere con i
fattori di una moltiplicazione. La separazione dei fattori nel codice si chiama
in inglese *disentanglement*, ed è il termine con cui la si trova nella
letteratura.

Nel 2019 Francesco Locatello e colleghi hanno addestrato più di dodicimila
modelli di questa famiglia, nelle varianti più diffuse e su sette insiemi di
dati, per rispondere a una sola domanda: alzare $\beta$, o usare una di quelle
varianti, separa davvero i fattori? La risposta ha due parti. La prima è un
teorema di impossibilità {cite}`locatello2019challenging`, cioè un risultato
che dimostra che un’operazione non si può fare, e non soltanto che è difficile:
è uno dei pochi teoremi di questo tipo che incontrerai.

Il teorema afferma che, senza ipotesi aggiuntive sul modello e sui dati,
separare i fattori senza supervisione è impossibile. La ragione si capisce con
un esempio. Supponiamo che l’encoder ci sia riuscito: la prima componente del
codice misura l’inclinazione della testa, la seconda quanta luce c’è. Ruotiamo
ora insieme quelle due componenti, come si ruota una coppia di assi disegnata
su un foglio: al posto di «inclinazione» e «luce» si ottengono due componenti
che contengono ciascuna un po’ di entrambe ({numref}`fig-assi-girati`).

```{figure} ../figures/assi-girati.svg
:name: fig-assi-girati
:alt: "Due riquadri affiancati con dentro la stessa nuvola di punti, negli stessi posti. A sinistra la nuvola è letta con una coppia di assi orizzontale e verticale, intestati «prima riga: inclinazione» e «seconda riga: luce»; a destra con una coppia di assi girata di 30 gradi. In tutti e due i riquadri è marcato lo stesso punto, con le linee tratteggiate che lo proiettano sui due assi: a sinistra si legge 0,50 e 0,90, a destra 0,88 e 0,53, e la sua distanza dal centro resta 1,03 in tutti e due."
:width: 100%

Ogni pallino è un codice, e le due nuvole sono la stessa nuvola: a spostarsi
sono gli assi, non i codici. Quello marcato resta dov'è, alla stessa distanza
dal centro, e cambiano soltanto i due numeri con cui lo si scrive: $0{,}50$ e
$0{,}90$ diventano $0{,}88$ e $0{,}53$.
```

Il prior non si accorge della rotazione. La gaussiana $\mathcal{N}(\mathbf{0},
\mathbf{I})$ è uguale in tutte le direzioni (in termini tecnici è isotropa), e
resta identica anche dopo una rotazione: se $\mathbf{R}$ è una matrice
ortogonale, cioè una rotazione o una riflessione degli assi,
$\mathbf{R}\mathbf{z}$ ha la stessa distribuzione di $\mathbf{z}$. Un decoder
che, prima di elaborare il codice, annulla la rotazione applicando
$\mathbf{R}^\top$ produce esattamente gli stessi dati, e la probabilità dei
dati $p_\theta(\mathbf{x})$ non cambia affatto.

Il teorema di Locatello e colleghi generalizza l’esempio a ogni prior a
componenti indipendenti, $p(\mathbf{z}) = \prod_j p(z_j)$. Per un prior di
questo tipo esistono infinite trasformazioni invertibili $f$ che lasciano
invariata la distribuzione di $\mathbf{z}$ e in cui ogni componente di
$f(\mathbf{z})$ dipende da tutte quelle di $\mathbf{z}$ ($\partial f_i /
\partial z_j \neq 0$ quasi ovunque). Trasformazioni come queste mescolano del
tutto i fattori senza che la verosimiglianza se ne accorga. Le due descrizioni,
quindi, sono ugualmente buone, e nei dati non c’è nessun motivo per preferire
alla coppia di assi ruotata quella di partenza, che a noi sembra sensata.

Un motivo per preferirla, in realtà, esiste, e non viene dalla verosimiglianza
ma dalla struttura dell’encoder. La posterior approssimata ha covarianza
diagonale: le sue ellissi sono allineate agli assi del latente, come ovali che
sul foglio non si possono inclinare. Una rotazione del latente le inclinerebbe,
e la famiglia delle gaussiane diagonali non sa rappresentare ellissi inclinate;
per questo l’ELBO, a differenza della verosimiglianza, cambia se si ruota il
latente. Questa asimmetria spinge le direzioni scelte dal modello verso quelle
della PCA {cite}`rolinek2019variational`. È un punto d’appoggio, e spiega
perché qualche fattore si separi invece di nessuno; ma la PCA cerca le
direzioni in cui i dati variano di più, e quelle direzioni non sono l’elenco
dei fattori.

La seconda parte della risposta, quella sperimentale, è la più scomoda. Fra i
dodicimila modelli, più del metodo scelto contavano il seme casuale, che fissa
fra l’altro i valori iniziali dei parametri della rete, e il valore degli
iperparametri, $\beta$ compreso. Nello studio non si è trovato un criterio per
sceglierli senza etichette: la selezione del modello senza supervisione resta
un problema aperto, e per ora si procede per tentativi.

Questo non rende inutile $\beta$: [regola quanta informazione porta il codice,
non quali fattori separa]{.pt-matita}.

## Quando il latente è fatto di simboli

Al codice si può chiedere anche un’altra proprietà, la più importante per i
capitoli successivi: che porti simboli invece di numeri, presi da un elenco
finito di cui decidiamo in anticipo soltanto la lunghezza. Il modello che lo fa
si chiama **VQ-VAE**, dove VQ sta per *vector quantization*, cioè
quantizzazione vettoriale. Ogni vettore prodotto dall’encoder viene sostituito
dal più vicino fra i vettori di un dizionario finito (*codebook*), e il codice
diventa così una sequenza di indici, cioè di simboli.

`````{tab} Elementare

Finora l’archivista scriveva numeri, cioè poteva annotare sulla scheda
qualunque sfumatura. Adesso gli si consegna un prontuario da riempire, con
milleventiquattro caselle, tante quante ne usano i codec audio per il suono. Il
numero delle caselle lo decidiamo noi; a riempirle, con le descrizioni tipiche
che ricorrono più spesso nei quadri, pensa lui. Da quel momento l’archivista
non descrive più niente: guarda il quadro, cerca la casella che gli somiglia di
più e ne scrive il numero. La scheda smette così di essere una fila di misure e
diventa una fila di numeri di catalogo.

Con il prontuario la manopola non ha più effetto: tutte le caselle hanno lo
stesso prezzo, e la scheda costa sempre lo stesso, comunque la si scriva.

Il vantaggio è enorme, perché una fila di numeri di catalogo è, alla lettera,
un testo: una sequenza di simboli presi da un alfabeto finito, come le parole
di una frase sono prese da un vocabolario. Su un testo fatto così si può mettere
al lavoro tutta la macchina costruita per il linguaggio, quella che indovina il
simbolo successivo. L’abbiamo già vista all’opera due volte: è così che una
macchina genera musica, ed è così che genera parlato.

C’è però un ostacolo, già annunciato nella sezione sull’ELBO. Il trucco che
faceva risalire le correzioni fino all’archivista funzionava perché lo scarto
si poteva decidere prima e poi applicare alla zona proposta. Fra la casella
numero tre e la numero quattro, invece, non c’è niente in mezzo, quindi [non
c’è nessuno scarto da decidere, e il trucco non si applica]{.pt-matita}. Serve
un’altra idea, che si trova nella {doc}`sezione sui codec
neurali </Audio/codec-neurali>`, dove il prontuario si chiamava tavolozza. Nel
percorso all’indietro si fa finta che la scelta della casella non ci sia, e la
correzione arriva all’archivista come se avesse consegnato la sua descrizione
esatta invece della casella più vicina. È un’approssimazione, ma funziona.

La stessa idea torna più avanti, nel capitolo sulle GAN, le reti che si
sfidano: nella {doc}`sezione sulle loro
evoluzioni </GAN/applicazioni-evoluzioni>` serve allo stesso scopo con le
immagini.

`````

`````{tab} Superiore

Il VQ-VAE {cite}`oord2017neural` rende discreto il latente: l’uscita
dell’encoder viene sostituita dalla voce più vicina di un dizionario appreso di
$K$ vettori, e il codice diventa una sequenza di indici in $\{1, \dots, K\}$.
Il modello è trattato per esteso nella {doc}`sezione sui codec
neurali </Audio/codec-neurali>`, dove serve a costruire un alfabeto per il
suono, e la {doc}`sezione sulle evoluzioni delle
GAN </GAN/applicazioni-evoluzioni>` lo riprende come base di VQ-GAN. Posto
$\mathbf{z}_e = e_\phi(\mathbf{x})$, e indicati con $\mathbf{e}_{k^\star}$ la
voce più vicina e con $\mathrm{sg}$ lo *stop-gradient*, l’obiettivo è

$$
\mathcal{L} = -\log p_\theta(\mathbf{x} \mid \mathbf{z}_q) + \lVert \mathrm{sg}[\mathbf{z}_e] - \mathbf{e}_{k^\star} \rVert^2 + \beta\, \lVert \mathbf{z}_e - \mathrm{sg}[\mathbf{e}_{k^\star}] \rVert^2,
\qquad
\mathbf{z}_q = \mathbf{z}_e + \mathrm{sg}[\mathbf{e}_{k^\star} - \mathbf{z}_e],
$$

dove il secondo termine avvicina il dizionario all’encoder e il terzo, la
*commitment loss*, trattiene l’encoder vicino al dizionario ($\beta = 0{,}25$
nel lavoro originale; è il $\beta$ del VQ-VAE, e con quello del $\beta$-VAE ha
in comune soltanto la lettera). Il decoder riceve $\mathbf{z}_q$, che nel
passaggio in avanti vale $\mathbf{e}_{k^\star}$ e nel passaggio all’indietro
trasmette il gradiente a $\mathbf{z}_e$ come se la quantizzazione fosse
l’identità, $\partial \mathcal{L} / \partial \mathbf{z}_e = \partial
\mathcal{L} / \partial \mathbf{z}_q$. È lo *straight-through estimator*
{cite}`bengio2013estimating`, che è distorto, perché il gradiente calcolato in
$\mathbf{e}_{k^\star}$ viene applicato in $\mathbf{z}_e$. Senza questa
riscrittura il primo termine non dipenderebbe da $\mathbf{z}_e$, e la
ricostruzione non insegnerebbe niente all’encoder.

Il punto debole del metodo è il dizionario. Una voce che nessun codice sceglie
non riceve gradiente da nessuno dei tre termini e resta inutilizzata, e la
capacità effettiva del dizionario scende sotto $K$. Il lavoro originale
propone, in appendice, di aggiornare le voci scelte con medie mobili
esponenziali invece che con il gradiente {cite}`oord2017neural`, ma nemmeno
così una voce mai scelta si muove; altri lavori, perciò, riavviano le voci
inutilizzate su codici presi dai dati {cite}`dhariwal2020jukebox`.

Vediamo ora dove si colloca il VQ-VAE in questa famiglia di modelli. [Con
un latente categorico la riparametrizzazione non è disponibile]{.pt-matita}:
non esiste una scrittura $\mathbf{z} = g(\boldsymbol{\epsilon}, \phi,
\mathbf{x})$ derivabile in $\phi$, perché la mappa da $\phi$ a un indice è
costante a tratti e ha derivata nulla quasi ovunque. Le strade possibili sono
tre, e si incontrano in punti diversi. Lo stimatore a punteggio della sezione
sull’ELBO si applica, ma ha una varianza elevata. Un rilassamento continuo come
la Gumbel-softmax è adottato da wav2vec 2.0, che compare nella {doc}`sezione
sulle rappresentazioni
auto-supervisionate </Audio/rappresentazioni-auto-supervisionate>`. Lo
straight-through estimator, infine, copia all’indietro il gradiente saltando la
quantizzazione, ed è la scelta del VQ-VAE.

Dell’ELBO, inoltre, resta poco. Con prior uniforme sugli indici e posterior
deterministica, il termine di divergenza vale $\log K$ per ogni posizione ($n
\log K$ per una sequenza di $n$ indici), cioè è una costante: esiste, ma non ha
gradiente e non partecipa all’ottimizzazione. Si minimizza perciò la
ricostruzione più due termini che nell’ELBO non compaiono affatto, e che
servono a tenere allineati dizionario ed encoder. Il prior sugli indici viene
semmai appreso in un secondo momento, con un modello autoregressivo sulla
sequenza di simboli; a generare è quel modello, e non il VQ-VAE.

`````

## Quattro macchine, adesso che si sa come sono fatte

Il modello a variabile latente è all’opera in quattro sezioni di capitoli
diversi, e a questo punto si può dire che cosa fa in ciascuna. Due di quei
capitoli vengono prima, e lì al posto della derivazione c’era una promessa; gli
altri due vengono dopo, e possono darla per acquisita.

**Nei {doc}`codec neurali </Audio/codec-neurali>`**, per costruire un alfabeto
del suono. Il codice è fatto di simboli e non di numeri: è quindi il caso in
cui la riparametrizzazione non si applica e serve lo straight-through.

**Nell’{doc}`offline reinforcement
learning </DeepReinforcementLearning/offline-rl>`**, dove si impara a decidere
da partite già giocate senza poterne giocare di nuove, il modello ha l’uso più
insolito dei quattro: non serve né a generare né a comprimere, ma a delimitare
le azioni ammissibili. Un VAE condizionato allo stato si addestra
sulle coppie di stato e azione presenti nei dati, e genera le azioni plausibili
in quello stato; l’agente sceglie poi la migliore soltanto fra queste, invece
che fra tutte, così da non valutare azioni che nei dati non compaiono mai.

**In {doc}`Stable Diffusion </ModelliDiffusione/stable-diffusion>`**, per far
funzionare un generatore di immagini su un computer di casa. All’autoencoder
non si chiede affatto di generare, ma soltanto di ridurre le immagini di
quarantotto volte, così che il generatore possa lavorare su una
rappresentazione piccola. L’autoencoder viene addestrato per primo, e poi non
impara più; il costo di descrizione, che tiene i codici raccolti, ha di
proposito un peso piccolissimo. Il difetto misurato nella sezione sull’ELBO,
cioè lo scarto fra il prior e l’insieme effettivo dei codici, in questo caso
non viene risolto ma aggirato, perché è un altro modello a produrre i codici
da decodificare.

**Nei {doc}`mondi in miniatura </WorldModels/mondi-in-miniatura>`**, in cui un
programma si allena immaginando invece che giocando, per comprimere un
fotogramma di videogioco in trentadue numeri. In quel caso conta la regolarità
dello spazio latente: se lo spazio avesse dei buchi, il modello che immagina il
fotogramma successivo produrrebbe presto un codice a cui non corrisponde
nessuna immagine, e il sogno si interromperebbe dopo pochi passi.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Si può mettere una manopola sul costo della scheda e chiedere all’archivista
  di essere ancora più sintetico. Sulle quattro tacche provate il compromesso
  va sempre nello stesso verso: la scheda costa meno e la copia peggiora, e su
  nessuna tacca migliorano tutte e due.
- Girando la manopola le righe della scheda si spengono, e non sempre una alla
  volta: già al valore normale quattro righe su otto restano a zero. A
  decidere quante righe usare, cioè la dimensione del latente, è la rete, in
  base a quanto costano, e non il numero di righe dichiarato all’inizio.
- Se si gira troppo la manopola, l’archivista smette di scrivere: la scheda non
  governa più niente e il copista dipinge sempre lo stesso quadro.
- La manopola regola quanta informazione entra nella scheda, non che cosa
  significa ogni riga: muovendo una riga cambiano più cose insieme. È un fatto
  dimostrato, e non una difficoltà pratica: senza aiuti dall’esterno, e senza
  qualche idea in più su com’è fatta la macchina, i fattori di un dato non si
  separano. Nel 2019 uno studio su dodicimila modelli ha mostrato che in
  pratica il sorteggio iniziale e la posizione delle manopole contano più del
  metodo scelto.
- La scheda può essere fatta di simboli invece che di numeri, e allora diventa
  un testo su cui si può mettere al lavoro la macchina del linguaggio. Per
  addestrare l’archivista serve però un’altra idea, perché con i simboli il
  trucco delle correzioni non funziona più.
- Questa macchina lavora in quattro capitoli, due già letti e due che verranno:
  costruisce l’alfabeto dei codec audio, fa da recinto attorno alle mosse
  ammissibili quando si impara da partite già giocate, comprime le immagini per
  Stable Diffusion e riassume i fotogrammi dei mondi in miniatura.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- $\beta$-VAE {cite}`higgins2017beta`: il termine $D_{\mathrm{KL}}(q_\phi
  \,\|\, p)$ pesato da $\beta$, ricavabile come lagrangiana di «massimizza la
  ricostruzione con $D_{\mathrm{KL}} \le \varepsilon$». Con un decoder
  gaussiano di varianza $\sigma^2$ fissata non è nemmeno un parametro nuovo,
  perché $\beta = 2\sigma^2$; con $\sigma^2$ appreso l’equivalenza cade, e con
  un decoder di Bernoulli, come quello usato per le cifre, non esiste alcun
  $\sigma^2$ da regolare: qui $\beta$ è un parametro a tutti gli effetti.
- Su cifre 8x8 con $L = 8$, passando da $\beta = 0{,}5$ a $\beta = 4$, la
  ricostruzione va da 18,6 a 27,1 nat e le componenti con $D_{\mathrm{KL}} >
  0{,}05$ scendono da 6 a 0 (un addestramento per valore, con un seme fisso). A
  scegliere la dimensione effettiva del latente è l’ottimizzazione, non chi
  scrive `LATENTE = 8`.
- Alzare $\beta$ non garantisce la separazione dei fattori:
  {cite}`locatello2019challenging` dimostra che, senza ipotesi induttive sul
  modello e sui dati, la separazione è impossibile in modo non supervisionato.
  Su oltre 12 000 modelli, lo stesso studio misura che il seme e gli
  iperparametri contano più della scelta del metodo, e non trova nessun modo di
  fissare né l’uno né gli altri in assenza di etichette: per gli autori la
  selezione del modello senza supervisione resta un problema aperto.
- Latente discreto (VQ-VAE {cite}`oord2017neural`): la riparametrizzazione non
  si applica, perché la mappa è costante a tratti. Le tre alternative, che si
  incontrano in punti diversi, sono lo stimatore a punteggio, la Gumbel-softmax
  e lo *straight-through*. Nell’ELBO del VQ-VAE il termine di divergenza
  vale $\log K$ per ogni posizione ed è quindi costante: esiste, ma non ha
  gradiente. Nell’obiettivo compaiono invece due termini estranei all’ELBO, che
  allineano dizionario ed encoder. Lo scostamento più importante è un altro: lo
  *straight-through* dà un gradiente distorto, quindi non si sta più
  ottimizzando un limite inferiore in senso stretto. Il difetto tipico sono le
  voci del dizionario che nessun codice sceglie, e che restano inutilizzate.
- Quattro usi in altrettanti capitoli, due già letti e due che verranno:
  tokenizzazione del suono (codec neurali) e vincolo di supporto sulle azioni
  (offline RL); poi compressione percettiva (Stable Diffusion) e riassunto
  dello stato (world model).
```

`````

Il modello sa ora fare due cose insieme: comprimere un dato in poche componenti
e restituire un dato nuovo partendo da un codice che nessun dato ha mai
prodotto. Le fa bene, ma senza eccellere in nessuna: le immagini che genera
sono sfocate, per due ragioni. La prima è che il decoder è fattorizzato, cioè
decide ogni pixel indipendentemente dagli altri, e per questo disegna la media
delle immagini compatibili con un codice. La seconda è che l’obiettivo
penalizza molto il modello se trascura qualcosa che esiste e poco se inventa
qualcosa che non esiste, e nel dubbio il modello copre più del necessario.

Il {doc}`capitolo sulle GAN </GAN/overview>`, che segue, descrive modelli che
rinunciano alla verosimiglianza. Il generatore definisce ancora una
distribuzione da cui si sa campionare, ma di cui non si calcola la densità. Non
ci sono né un limite inferiore né un costo di descrizione, e al posto di
quell'obiettivo c'è il giudizio di una seconda rete, il discriminatore, che
esamina il risultato e dice se è credibile. Si perde la possibilità di dire
quanto un dato sia probabile; in cambio i campioni sono di norma più nitidi,
anche se l’addestramento è meno stabile.
