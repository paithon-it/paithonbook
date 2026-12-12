---
titolo_ricerca: "Monte Carlo tree search: da AlphaGo ad AlphaZero"
descrizione: "Come funziona la ricerca ad albero Monte Carlo: come un agente
  simula le mosse prima di sceglierle, da AlphaGo ad AlphaZero, fino ai modelli
  linguistici."
---
# Pensare prima di agire: la ricerca ad albero Monte Carlo

Finora la policy ha sempre scelto d'istinto: è una funzione che associa
un'azione a ogni stato, e la rete la calcola in un solo passaggio, senza
guardare a ciò che potrebbe accadere dopo. Un giocatore forte, invece, prima
di muovere esamina qualche continuazione possibile e ne valuta l'esito.

Per esaminare le continuazioni in modo sistematico esiste un algoritmo, la
**ricerca ad albero Monte Carlo** (*Monte Carlo tree search*, MCTS). Lo si
ritrova in AlphaGo e nei suoi successori, AlphaZero e MuZero. Compare anche
in alcuni esperimenti sui modelli linguistici (i programmi che scrivono testo,
come quelli su cui si basano gli assistenti conversazionali), nei quali il
modello esplora più ragionamenti prima di rispondere.

La {doc}`sezione sulle tre cose che la ricerca dava per scontate
</Ricerca/quando-il-mondo-non-si-conosce>` si era chiusa su un problema
aperto. Per interrompere l'esplorazione a metà dell'albero, la ricerca
classica ha bisogno di una formula che valuti la posizione raggiunta, e nel Go
nessuno è mai riuscito a scriverla a mano. [La via d'uscita è stata rinunciare
alla formula e affidarsi al conteggio]{.pt-matita}: da quella posizione si
giocano molte partite a caso, e si conta come finiscono. L'idea è semplice, ma
richiede un metodo, perché le partite possibili sono troppe per giocarle
tutte.

Il metodo deve decidere, a ogni bivio dell'albero, quale mossa esplorare, e
lì si ripresenta il dilemma della {doc}`sezione sui bandit
</ReinforcementLearning/banditi>`: conviene provare la mossa che finora ha dato
i risultati migliori, oppure una che si conosce ancora poco?

`````{tab} Elementare

C'è una fila di leve, e dietro ciascuna leva c'è una stanza con un'altra fila
di leve. Si tira una leva, si passa nella stanza, si tira ancora, e si va
avanti così finché una porta non dà sull'uscita, dove si scopre se si è vinto
o perso. Le strade possibili sono troppe per percorrerle tutte. Negli scacchi,
ad esempio, dopo tre mosse per giocatore le continuazioni possibili sono
milioni, e nel Go sono molte di più.

Conviene spingersi a fondo solo lungo le strade che portano spesso alla
vittoria, ma per sapere quali sono bisognerebbe averle già percorse. È il
dilemma delle slot machine, il problema dei «bandit a più braccia» (una slot
machine è un bandito con una sola leva, e qui le leve sono tante), e si
ripresenta in ogni stanza.

Chi esplora porta con sé un blocchetto di foglietti. Accanto a ogni leva che
prova appende un foglietto, e su questo annota due cose: una tacca per ogni
volta che ha tirato quella leva, e il risultato medio ottenuto da lì in
avanti. Poi torna all'ingresso e ricomincia, migliaia di volte.

Ogni giro è fatto di quattro passi. Nel primo, finché incontra leve che hanno
già il loro foglietto, chi esplora sceglie la leva che conviene di più
tenendo conto di due cose: un buon risultato medio e poche tacche, perché una
leva provata poco merita curiosità (la **selezione**). Quanto debba contare la
curiosità rispetto al risultato medio si stabilisce prima di cominciare. Nel
secondo passo, alla prima leva senza foglietto, ne appende uno bianco
(l’**espansione**). Nel terzo, da lì tira leve a caso e in fretta fino
all'uscita, solo per vedere come va a finire (la **simulazione**). Nel quarto
rifà la strada al contrario e annota l'esito su ogni foglietto che incontra
(la **risalita**).

Le stanze si alternano: in una sceglie chi esplora, nella successiva il suo
avversario. Poiché una vittoria per l'uno è una sconfitta per l'altro, sui
foglietti delle stanze dell'avversario lo stesso esito si annota al rovescio.

Dopo qualche migliaio di giri le stanze non sono state visitate tutte allo
stesso modo, ed è l'effetto cercato: lungo certi percorsi si trovano foglietti
fitti di tacche per venti stanze di fila, lungo altri una sola tacca sulla
prima leva.

Alla fine, per la mossa vera, si tira la leva con più tacche, e non quella con
la media migliore. Una media alta può nascere da due tiri fortunati, mentre
una leva tirata mille volte è stata scelta in mille giri, e ogni volta avrebbe
potuto essere scartata.

Con un consiglio si arriva prima: qualcuno che conosce il posto ha segnato in
ogni stanza, a occhio, le due o tre leve da provare per prime. I primi giri
seguono queste indicazioni invece di trattare tutte le leve allo stesso modo.
Man mano che le tacche si accumulano, però, il consiglio conta sempre meno:
dopo mille tiri su una leva, il risultato osservato pesa più di qualunque
impressione a prima vista.

C'è un caso in cui il metodo si inceppa: una leva porta al premio più grande,
ma le prime tre volte, per sfortuna, non dà niente. Il suo foglietto riporta
tre tacche e tre esiti negativi, quindi la leva scivola in fondo alla lista, e
per riportarla in cima servono moltissimi altri giri. Continuando abbastanza
a lungo la leva verrebbe ritrovata, ma «abbastanza a lungo» può voler dire un
numero di giri che nessuno ha il tempo di fare.

In definitiva, la leva più tirata è la scelta più solida fra quelle esaminate,
ma delle stanze in cui non si è mai entrati non si sa niente.

`````

`````{tab} Superiore

La formulazione standard dell'algoritmo è **UCT** (*Upper Confidence bounds
applied to Trees*), dovuta a Kocsis e Szepesvári {cite}`kocsis2006bandit`, che
porta la regola UCB1 {cite}`auer2002finite` all'interno della pianificazione
basata su simulazioni. Nello stesso anno, e in modo indipendente, Coulom aveva
proposto una ricerca in cui l'albero cresce insieme alle simulazioni, e le
aveva dato il nome di *Monte Carlo tree search* {cite}`coulom2006efficient`.
UCT tratta ogni nodo come un bandit indipendente, le cui braccia sono le mosse
disponibili nel nodo, e nella fase di selezione sceglie

$$
a^\star = \arg\max_a \left[\, Q(s,a) + c \sqrt{\frac{\ln N(s)}{N(s,a)}}
\,\right],
$$

dove $N(s)$ è il numero di visite al nodo, $N(s,a)$ il numero di visite al
figlio corrispondente, $Q(s,a) = W(s,a)/N(s,a)$ la media dei ritorni osservati
passando per quel figlio e $c>0$ la costante che stabilisce il peso del
secondo termine. È la regola UCB1 della
{doc}`sezione sui bandit </ReinforcementLearning/banditi>`, con lo stesso
ottimismo di fronte all'incertezza e lo stesso decadimento logaritmico.

Il contributo di Kocsis e Szepesvári è la dimostrazione che, applicando la
regola ricorsivamente, la stima alla radice converge al valore ottimo. Lo
scarto della stima va come $O(\log n / n)$, e la probabilità di scegliere alla
radice un'azione non ottima tende a zero con velocità polinomiale nel numero
$n$ di simulazioni. Si tratta di garanzie asintotiche, da prendere alla
lettera: valgono nel limite, non nel caso peggiore.

L'anno dopo Coquelin e Munos {cite}`coquelin2007bandit` mostrarono che in
alberi profondi e sfavorevoli l'ottimismo di UCT può richiedere, prima che la
ricerca trovi il ramo migliore, un numero di simulazioni che cresce come una
torre di esponenziali, alta quanto la profondità. Proposero quindi una
variante che dà una garanzia sul caso peggiore: in essa l'intervallo di
confidenza è moltiplicato per un fattore che cresce esponenzialmente con la
profondità.

Nella risalita si aggiornano $N$ e $W$ in tutti i nodi del cammino. Nei giochi
a due giocatori il ritorno cambia di segno a ogni livello, poiché il guadagno
di un giocatore corrisponde alla perdita dell'avversario.

Terminata la ricerca, alla radice si gioca l'azione più visitata e non quella
con $Q(s,a)$ massimo, perché pochi ritorni fortunati bastano a gonfiare una
media, mentre alterano poco un conteggio.

AlphaGo e i suoi successori modificano due dei quattro passi introducendo le
reti neurali. Il primo cambiamento riguarda il termine di esplorazione, che
diventa **PUCT** ed è pesato da una probabilità a priori fornita dalla rete di
policy,

$$
U(s,a) = c_{\text{puct}}\, P(s,a)\,
\frac{\sqrt{\sum_b N(s,b)}}{1 + N(s,a)},
$$

in modo che la ricerca esamini per prime le mosse che la rete considera
plausibili, invece di trattarle tutte allo stesso modo; la costante
$c_{\text{puct}}$ ha qui il ruolo che $c$ aveva in UCT. La probabilità a priori
pesa soprattutto all'inizio, perché il denominatore $1 + N(s,a)$ ne riduce il
contributo man mano che si accumulano le visite effettive; quando le visite
sono molte, a decidere è $Q(s,a)$. In AlphaGo, nel 2016, $N$ conta soltanto i
rollout, cioè le simulazioni rapide del secondo cambiamento, mentre in AlphaGo
Zero conta tutte le visite. MuZero, infine, moltiplica il termine per un
fattore che cresce lentamente con il logaritmo delle visite al nodo.

Il secondo cambiamento riguarda la valutazione della foglia, e avviene in due
tappe da tenere distinte. Nella prima tappa AlphaGo (2016) conserva la
simulazione casuale, le affianca la rete di valore e calcola la media dei due
giudizi con pesi uguali,

$$
V(s_L) = (1-\lambda)\, v_\theta(s_L) + \lambda\, z_L ,
$$

dove $z_L$ è l'esito della simulazione, giocata fino alla fine con una policy
veloce, e $\lambda = 0{,}5$ è il peso con cui si combinano i due giudizi. La
notazione riprende quella dell'articolo originale, e non ha legami con il
$\lambda$ della *generalized advantage estimation* incontrata con il
{doc}`gradiente di policy <policy-gradient>`.

La simulazione rapida si chiama **rollout**, un termine che viene dal
backgammon, dove per valutare una posizione la si giocava molte volte fino
alla fine, tirando i dadi a caso {cite}`sutton2018reinforcement`; la strategia
veloce che guida la simulazione è la *rollout policy*. La simulazione casuale
sparisce del tutto solo nella seconda tappa, con AlphaGo Zero (2017), dove
basta la rete di valore. È la stessa tappa in cui spariscono le partite umane,
perché la ricerca guidata dalle sole reti produce da sé i dati con cui le reti
si addestrano.

Con AlphaGo Zero {cite}`silver2017mastering` la ricerca serve anche ad
addestrare la rete di policy. La distribuzione delle visite alla radice,
normalizzata, è una policy $\boldsymbol{\pi}$ migliorata rispetto a
$P(s,\cdot)$: nelle prime trenta mosse della partita la si usa così com'è per
scegliere la mossa da giocare, poi la si concentra sulla mossa più visitata.
Questa policy diventa il bersaglio della rete $(\mathbf{p}, v) = f_\theta(s)$,
addestrata minimizzando

$$
\mathcal{L}(\theta) = (z - v)^2 - \boldsymbol{\pi}^\top \log \mathbf{p} +
c_{\text{reg}}\,\lVert\theta\rVert^2 ,
$$

dove $z \in \{-1, +1\}$ è l'esito della partita di self-play e $c_{\text{reg}}$
il peso della regolarizzazione. Alla radice si aggiunge alla probabilità a
priori un rumore di Dirichlet, senza il quale la ricerca tornerebbe sempre
sulle mosse che la rete preferisce già.

Il termine PUCT di AlphaGo Zero, a differenza di UCB1, non contiene il
logaritmo e non eredita la garanzia di UCT: è un'euristica tarata sui dati.
Sullo stesso albero profondo e sfavorevole di Coquelin e Munos, anche le
varianti di AlphaGo e AlphaZero possono richiedere un numero di simulazioni
doppiamente esponenziale nella profondità prima di raggiungere la foglia
migliore {cite}`orseau2024super`.

Trasformando la policy proposta dalla rete in una policy migliore, MCTS fa da
operatore di miglioramento della policy: svolge lo stesso ruolo che nella
programmazione dinamica ha il passo di *policy improvement*, ma lo ottiene con
la ricerca invece che con un massimo esatto.

`````

L'idea vale ben oltre i giochi da tavolo: ovunque si possano simulare le
conseguenze di una scelta, si può pensare prima di agire. MuZero
{cite}`schrittwieser2020mastering`, ad esempio, la applica senza conoscere le
regole del gioco, perché impara un modello dalle partite giocate. Il modello
non ricostruisce la scacchiera pezzo per pezzo: ne conserva una
rappresentazione interna, limitata al minimo necessario per pianificare. La
{doc}`sezione sul RL basato su modello <model-based>` riprende l'argomento.

Ai modelli linguistici l'idea è stata applicata anche alla lettera, con una
ricerca ad albero fra i passi possibili di un ragionamento, guidata da una
rete addestrata a giudicare quali passi siano promettenti. I modelli che
ragionano a lungo, però, almeno quelli di cui si conosce la procedura,
imparano per lo più con il gradiente di policy, su ragionamenti scritti un
passo dopo l'altro, senza alcun albero.

## In pratica: le visite si concentrano

Vogliamo verificare che la ricerca concentri le visite dove il gioco promette
di più, e che l'albero cresca quindi sbilanciato, profondo da una parte e
appena abbozzato dall'altra. Consideriamo un albero giocattolo con due strade
a ogni bivio e quattro bivi in fila, cioè $2\times2\times2\times2 = 16$ finali
possibili, ciascuno con il proprio valore. La radice è il punto di partenza
dell'albero, e le foglie sono i sedici finali. Fra le foglie ne mettiamo noi
una con un valore alto, nascosta in mezzo alle altre, che ricevono valori
estratti a caso. Noi conosciamo tutti e sedici i valori, l'algoritmo no:
sappiamo quindi qual è il finale migliore, e lo scopo dell'esperimento è
vedere se la ricerca riesce a trovarlo. Il giocatore è uno solo, per cui nella
risalita lo stesso ritorno si somma in tutti i nodi del cammino, senza il
cambio di segno dei giochi a due.

Se un dado lanciato una volta dà sei, non si può concludere che quel dado dia
sempre sei: si è misurato quel lancio, non il dado. Lo stesso vale per un
algoritmo che a ogni passo compie scelte casuali. Per questo l'esperimento
sull'albero giocattolo si ripete sessanta volte, cambiando ogni volta il
*seme*, cioè il numero da cui parte l'estrazione casuale. In un computer il
caso è una sequenza calcolata, non un caso vero, e dipende interamente da quel
numero iniziale: cambiarlo è il modo di rifare l'esperimento da capo. Qui il
seme decide sia le scelte casuali della ricerca sia i valori delle altre
quindici foglie: le sessanta prove sono quindi sessanta alberi diversi, e in
alcuni la foglia migliore è una di quelle estratte a caso, non quella nascosta
da noi. Non ci si ferma a un risultato solo: se ne guardano il valore centrale
(la mediana: metà delle sessanta prove sta sotto, l'altra metà sopra) e gli
estremi.

```python
import math
import numpy as np

# Un albero giocattolo: profondità 4, due mosse per nodo, 16 foglie.
# I valori delle foglie li conosciamo, così sappiamo qual è la risposta giusta.
PROFONDITA, RAMI = 4, 2
PRIME = (RAMI ** PROFONDITA - 1) // (RAMI - 1)   # indice della prima foglia

def figli(nodo):
    return [nodo * RAMI + 1 + k for k in range(RAMI)]

def foglia(nodo):
    return nodo >= PRIME

def cerca(seme, iterazioni=2000):
    """Una partita di MCTS completa, con il proprio seme casuale."""
    rng = np.random.default_rng(seme)
    valori_foglie = rng.uniform(0, 1, RAMI ** PROFONDITA)
    valori_foglie[6] = 0.98                  # la foglia buona, nascosta in mezzo
    migliore = int(valori_foglie.argmax())
    N, W = {0: 0}, {0: 0}                    # visite e somma dei ritorni

    def uct(nodo, c=1.4):
        """UCB1 su un bivio dell'albero: è la formula della sezione bandit."""
        padre = N[nodo]
        def punteggio(f):
            if N.get(f, 0) == 0:
                return float("inf")          # mai provato: massimamente urgente
            return W[f] / N[f] + c * math.sqrt(math.log(padre) / N[f])
        return max(figli(nodo), key=punteggio)

    def simula(nodo):
        """Discesa a caso fino a una foglia: la stima grezza di questo nodo."""
        while not foglia(nodo):
            nodo = int(rng.choice(figli(nodo)))
        return valori_foglie[nodo - PRIME]

    for _ in range(iterazioni):
        nodo, cammino = 0, [0]
        while not foglia(nodo) and all(N.get(f, 0) > 0 for f in figli(nodo)):
            nodo = uct(nodo)                                      # 1. SELEZIONE
            cammino.append(nodo)
        if not foglia(nodo):
            nodo = next(f for f in figli(nodo) if N.get(f, 0) == 0)  # 2. ESPANSIONE
            cammino.append(nodo)
            N[nodo] = W[nodo] = 0
        ritorno = simula(nodo)                                    # 3. SIMULAZIONE
        for n in cammino:                                         # 4. RISALITA
            N[n] += 1
            W[n] += ritorno

    visite = np.array([N.get(PRIME + i, 0) for i in range(RAMI ** PROFONDITA)])

    def ramo(i):                             # da quale ramo della radice pende
        f = PRIME + i
        while (f - 1) // RAMI != 0:
            f = (f - 1) // RAMI
        return f

    n = ramo(migliore)                       # il ramo che porta alla foglia buona
    altro = next(f for f in figli(0) if f != n)
    return {
        "rami": [N[f] for f in figli(0)],
        "quota": visite[migliore] / visite.sum(),
        "ramo_buono": N[n],
        "azzecca": N[n] == max(N[f] for f in figli(0)),   # la mossa più visitata
        # di quanto la foglia migliore batte la migliore dell'altro ramo:
        # dice se una scelta sbagliata e' un errore o un pareggio
        "scarto": valori_foglie[migliore] - max(
            valori_foglie[i] for i in range(RAMI ** PROFONDITA) if ramo(i) == altro),
    }

e = cerca(seme=7)
print(f"seme 7 | visite ai due rami dalla radice: {e['rami']}")
print(f"seme 7 | quota delle visite sulla foglia migliore: {e['quota']:.1%}")
print(f"         tirando a caso sarebbe stata: {1 / RAMI ** PROFONDITA:.1%}")

# Lo stesso esperimento su sessanta semi: quanto è rappresentativo quel numero?
prove = [cerca(s) for s in range(60)]
quote = np.array([p["quota"] for p in prove])
buoni = np.array([p["ramo_buono"] for p in prove])
print(f"\n60 semi | quota sulla foglia migliore: mediana {np.median(quote):.1%}, "
      f"da {quote.min():.1%} a {quote.max():.1%}")
print(f"          metà centrale fra {np.percentile(quote, 25):.1%} "
      f"e {np.percentile(quote, 75):.1%}")
print(f"          visite al ramo giusto: mediana {np.median(buoni):.0f}, "
      f"da {buoni.min()} a {buoni.max()}")
sbagliati = np.array([not p["azzecca"] for p in prove])
scarti = np.array([p["scarto"] for p in prove])
print(f"          la mossa più visitata è il ramo sbagliato in "
      f"{sbagliati.sum()} semi su 60")
print(f"          in quei semi la foglia migliore batte l'altro ramo di "
      f"{np.median(scarti[sbagliati]):.3f}, contro {np.median(scarti):.3f} su 60")
```

Con il seme $7$, quello dell'esempio, il ramo che porta alla foglia buona
riceve 1922 visite su 2000, e l'altro ramo $78$. La ricerca ha concentrato le
visite, ma non ha mai smesso di guardare anche l'altro ramo: il termine di
esplorazione di UCB1 cresce con il logaritmo delle visite al padre, e un ramo
trascurato abbastanza a lungo torna prima o poi in cima alla lista. In fondo
all'albero, il $58\%$ di tutte le visite finisce sulla foglia migliore, contro
il $6{,}2\%$ che le spetterebbe scegliendo a caso, cioè una foglia su sedici.

Su sessanta semi, però, quella quota ha mediana $50{,}5\%$ e varia fra il
$16\%$ e l’$89\%$; se si scartano le quindici prove più basse e le quindici
più alte, le trenta centrali stanno fra il $33\%$ e il $60\%$. Le visite al
ramo giusto hanno mediana $1582$ e vanno da $593$ a $1965$: il $1922$ del seme
$7$ è quindi vicino al massimo osservato.

In nove semi su sessanta il ramo più visitato alla radice non contiene la
foglia migliore. Esaminati da vicino, però, quei nove casi sono pareggi e non
errori. In quei semi la foglia migliore supera l'altro ramo di $0{,}004$ (in
mediana), contro uno scarto mediano di $0{,}032$ su tutte e sessanta le prove:
la ricerca sta scegliendo fra due rami che valgono quasi lo stesso.

La regola «si gioca la mossa più visitata» resta comunque una regola pratica,
e non una certezza. Il motivo non sta in questi nove semi, ma nel fatto che la
garanzia di UCT vale soltanto alla lunga, con un numero di simulazioni che
cresce senza limite.

[La quota varia da un seme all'altro, ma la forma no: l'albero cresce
sbilanciato su tutti e sessanta i semi]{.pt-matita}, e in nessuno le visite si
distribuiscono in modo uniforme. Se però avessimo conservato soltanto il
numero del seme $7$, con il suo decimale così netto, l'algoritmo sarebbe
sembrato più preciso, e la regola della mossa più visitata più sicura di
quanto sia. Per questa ragione i risultati, in questo campo, si riportano su
molte ripetizioni e non su una sola.

## Da AlphaGo ad AlphaZero

Torniamo alla mossa 37 con cui si apre la {doc}`sezione sul gradiente di policy
<policy-gradient>`, e al programma che l'ha giocata. AlphaGo
{cite}`silver2016mastering` combinava più
algoritmi: una rete di policy, che proponeva le mosse promettenti; una rete di
valore, che stimava quale giocatore fosse in vantaggio; e la ricerca ad albero
Monte Carlo, che usava entrambe le reti per esplorare in profondità soltanto
le linee di gioco più sensate.

Per valutare la posizione raggiunta in fondo alla ricerca, AlphaGo (2016) non
si affidava soltanto alla rete di valore: faceva la media, con pesi uguali,
fra il giudizio della rete e l'esito di una partita giocata rapidamente fino
alla fine. Con AlphaGo Zero, l'anno dopo, basterà la sola rete.

```{figure} ../figures/alphago-2016.svg
:name: fig-alphago
:alt: "In alto, staccato e in tratteggio, il punto di partenza del 2016: le partite umane su cui la rete di policy viene addestrata all'inizio, con l'annotazione che è il passo che AlphaGo Zero eliminerà. Sotto, il ciclo chiuso come lo realizzano i successori di AlphaGo: il self-play genera partite che il sistema gioca contro sé stesso; dalle partite si affinano due reti, quella di policy che propone le mosse e quella di valore che stima chi sta vincendo; le due reti guidano a loro volta una ricerca ad albero Monte Carlo, che gioca meglio di entrambe e produce le partite dell'iterazione successiva. Il ritorno dalla ricerca al self-play è la novità di AlphaGo Zero: nel 2016 le partite di self-play le giocava la sola rete di policy."
:width: 92%

Il ciclo che si alimenta da solo, come lo chiudono i successori di AlphaGo, e
il passo iniziale da cui parte. Nel 2016 quel passo usa ancora le partite
umane: è la parte tratteggiata, la prima che i successori elimineranno. Il
ritorno dalla ricerca al self-play non c'era ancora: lo introduce AlphaGo Zero.
```

Il ciclo di {numref}`fig-alphago` spiega come i successori di AlphaGo abbiano
potuto fare a meno delle partite umane, e si fonda su un fatto semplice: [la
ricerca gioca meglio delle due reti che la guidano]{.pt-matita}. La rete,
infatti, propone una mossa guardando soltanto la posizione, mentre la ricerca,
prima di decidere, prova più di mille continuazioni (AlphaGo Zero ne esegue
$1600$ per mossa, circa quattro decimi di secondo di calcolo). Con abbastanza
simulazioni la mossa scelta dalla ricerca è migliore di quella che la rete
avrebbe scelto da sola, e diventa un esempio da cui la rete può imparare. La
ricerca è così una fonte di supervisione interna: non serve un maestro
esterno, perché basta giocare contro sé stessi e imparare dalle mosse a cui la
ricerca ha portato.

Nel 2016 AlphaGo non chiudeva ancora il ciclo: nelle partite contro sé stesso
giocava la sola rete di policy, senza ricerca, e la ricerca interveniva
soltanto nelle partite vere. La rete di policy aveva imparato prima a imitare
le partite umane, e poi si era perfezionata giocando contro sé stessa. La rete
di valore, invece, si era addestrata soltanto su posizioni tratte da quelle
partite di self-play: sulle partite umane, dove posizioni consecutive quasi
identiche condividono lo stesso esito, imparava a memoria i risultati invece
di stimarli.

Un anno dopo **AlphaGo Zero** {cite}`silver2017mastering` elimina anche le
partite umane: parte dalle sole regole del Go e impara *tabula rasa*, cioè dal
nulla, giocando soltanto contro copie di sé stesso, fino a battere nettamente
la versione che aveva sconfitto Lee Sedol.

Nel 2018 **AlphaZero** {cite}`silver2018general` generalizza il metodo, cioè
l'unione di apprendimento per rinforzo, ricerca ad albero e reti profonde: lo
stesso programma, senza modifiche specifiche per ciascun gioco, padroneggia
Go, scacchi e shogi (gli scacchi giapponesi). Negli scacchi batte Stockfish,
nello shogi Elmo e nel Go il proprio predecessore AlphaGo Zero, nella versione
addestrata per tre giorni (non in quella, più forte, addestrata per quaranta).

## Un ultimo salto: allineare i modelli linguistici

Il meccanismo di fondo dell'apprendimento per rinforzo, cioè aumentare la
probabilità di ciò che riceve un giudizio positivo, è oggi al centro
dell'allineamento dei modelli linguistici, la fase che segue il loro
addestramento sui testi.

Allineare un modello significa portarlo a fare ciò che si aspetta chi lo
interroga. Non è un risultato scontato, perché un modello linguistico, in
partenza, sa fare una cosa sola: prevedere come prosegue un testo. Alla
richiesta «spiegami perché il cielo è azzurro» un modello che si limita a
continuare il testo può benissimo rispondere con un'altra domanda, o con
l'indice di un libro di fisica: sono continuazioni plausibili, ma non sono la
risposta che si voleva. L'allineamento serve a colmare questa distanza.

```{figure} ../figures/instructgpt-2022.svg
:name: fig-instructgpt
:alt: "Il ciclo dell'RLHF, in tre riquadri: alcune persone ordinano per preferenza più risposte allo stesso prompt; da questi ordinamenti si addestra un modello di ricompensa (reward model) che impara ad assegnare punteggi; il modello di ricompensa guida infine l'ottimizzazione della policy del modello linguistico, che genera, viene valutata e aggiornata."
:width: 100%

Come il giudizio umano diventa un numero. Le persone non assegnano voti, ma
mettono in ordine le risposte, e il *reward model* (il modello di ricompensa)
traduce quell'ordine in un punteggio che l'ottimizzazione può usare.
```

Nel primo riquadro di {numref}`fig-instructgpt` alle persone si chiede di
ordinare le risposte, non di dare loro un voto. Quando confrontano due risposte,
persone diverse danno giudizi in buona misura coerenti fra loro; quando
assegnano un voto da uno a dieci sono molto meno coerenti, e ciascuna usa una
scala diversa.

Nell’**RLHF** (*Reinforcement Learning from Human Feedback*, cioè
apprendimento per rinforzo dal giudizio umano; {cite}`christiano2017deep`,
{cite}`ouyang2022training`) le risposte del modello sono le azioni. I
valutatori umani indicano quali risposte preferiscono, e le loro preferenze
servono ad addestrare un *modello di ricompensa*, che da quel momento assegna
il premio a ogni risposta. Con PPO si corregge poi la policy del modello, cioè
la sua tendenza a produrre certe risposte, nella direzione di ciò che le
persone apprezzano, mentre una penalità mantiene la policy vicina al modello
di partenza. La misura di questa distanza (la divergenza di Kullback-Leibler)
e gli altri dettagli si trovano nella {doc}`sezione sul post-addestramento
</Transformers/post-training>`. [La stessa famiglia di metodi che ha affinato
la policy di AlphaGo orienta oggi un assistente verso le risposte che le
persone preferiscono]{.pt-matita}.

La figura comincia dagli ordinamenti, ma prima di questi c'è un passo che non
mostra: il modello viene addestrato a imitare risposte scritte da persone,
cioè a copiare un esperto. Questo passo si chiama clonazione comportamentale
ed è la soluzione più immediata; la {doc}`sezione sull'imitazione <imitazione>`
ne analizza il funzionamento e spiega perché non basta.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- La ricerca ad albero Monte Carlo è il "pensare prima di muovere": migliaia
  di volte si scende nell'albero delle possibilità scegliendo dove conviene, si
  prova un ramo nuovo, si gioca a caso fino alla fine e si riporta indietro il
  risultato. L'albero cresce sbilanciato di proposito, profondo dove promette e
  appena abbozzato altrove, e la mossa scelta è la più visitata, non quella con
  la media più alta. Questa regola è però pratica, non un teorema: la sua
  garanzia vale soltanto alla lunga. Su sessanta ripetizioni l'albero cresce
  sempre sbilanciato, ma *quanto* sia sbilanciato cambia parecchio; e nei nove
  casi in cui la mossa più visitata non porta alla foglia migliore, i due rami
  valgono quasi lo stesso. Per questo i risultati si contano su molte prove e
  non su una.
- AlphaGo e AlphaZero uniscono la strategia, la stima di chi sta vincendo e
  l'esplorazione ad albero. Nel 2016 la ricerca si affidava per metà alla rete
  e per metà alle partite giocate a caso; solo con AlphaGo Zero, l'anno dopo,
  basta la rete. Nell’RLHF la stessa coppia di strategia e giudice, con il
  giudice addestrato sulle preferenze delle persone, serve ad allineare i
  modelli linguistici.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- MCTS/UCT applica UCB1 a ogni nodo dell'albero,
  $Q(s,a) + c\sqrt{\ln N(s)/N(s,a)}$, e alterna selezione, espansione,
  simulazione e risalita; le garanzie sono asintotiche, non sul caso peggiore.
  AlphaGo sostituisce il termine di esplorazione con PUCT, pesato dalla policy
  a priori, e calcola la *media* fra rete di valore e rollout
  ($\lambda=0{,}5$); la simulazione casuale sparisce solo con AlphaGo Zero. La
  distribuzione delle visite alla radice è una policy migliorata: in AlphaGo
  Zero diventa il bersaglio della rete di policy, e così la ricerca produce da
  sé i dati del *self-play*.
- AlphaGo/AlphaZero uniscono policy, valore e ricerca ad albero; RLHF applica
  PPO all'allineamento degli LLM.
```
`````
