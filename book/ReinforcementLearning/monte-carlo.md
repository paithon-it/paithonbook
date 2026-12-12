---
titolo_ricerca: "Metodi Monte Carlo nel reinforcement learning"
descrizione: "Come un agente impara giocando fino in fondo e facendo la media
  dei risultati: differenze dalla programmazione dinamica, controllo e metodi
  off-policy."
---
# Giocare fino in fondo: i metodi Monte Carlo

Nel 1946, a Los Alamos, Stanisław Ulam era in convalescenza e passava le
giornate giocando a solitario. A un certo punto si chiese con quale probabilità
un solitario riesce, cioè con quale probabilità tutte le carte finiscono al loro
posto. Provò a calcolarla con la combinatoria, contando tutti i modi in cui le
carte si possono disporre, ma non riuscì a concludere il calcolo. Gli venne
allora l'idea di aggirare il problema: invece di calcolare la probabilità,
giocare cento partite e contare quante vanno a buon fine. Ne parlò con John von
Neumann, e Nicholas Metropolis propose di dare al metodo il nome del casinò di
Monte Carlo, dove uno zio di Ulam andava a perdere i soldi presi in prestito dai
parenti {cite}`metropolis1987beginning`.

L'idea di Ulam permette di andare oltre il punto in cui si è fermata la
{doc}`sezione sugli MDP <mdp-valore>`. Il metodo di quella sezione, la value
iteration, calcolava i valori delle caselle aggiornandoli finché non smettevano
di cambiare. Per farlo, però, richiedeva la mappa dell'ambiente, cioè sapere
per ogni azione in quale stato si finisce e quale ricompensa si ottiene. Quando
la mappa non è disponibile resta una strada che non richiede alcuna conoscenza
dell'ambiente: far giocare all'agente molte partite intere, osservare come sono
andate e calcolare la media dei risultati.

## Giocare, e poi fare la media

Ricordiamo che il ritorno, definito nella sezione sugli MDP, è la somma delle
ricompense raccolte da un certo istante fino alla fine della partita; in questa
somma le ricompense che arrivano più tardi contano meno. Il valore di uno stato
è un valore atteso, cioè il ritorno medio che si ottiene partendo da quello
stato. Un valore atteso si stima con la media campionaria, ossia con la media
di molti casi indipendenti, e qui i casi sono i ritorni osservati nelle partite
giocate.

`````{tab} Elementare

Vuoi sapere quanto vale, negli scacchi, una certa posizione. C'è un modo per
saperlo che non richiede di capire nulla di scacchi: da quella posizione giochi
mille partite fino allo scacco matto e ogni volta annoti com'è finita, con un
punto se hai vinto e zero se hai perso. La media di quei mille numeri è la tua
percentuale di vittorie, e se è alta la posizione è buona.

Lo stesso conteggio, nella {doc}`sezione del capitolo sulla
ricerca </Ricerca/quando-il-mondo-non-si-conosce>`, prendeva il posto del
giudizio sulle posizioni del Go. C'è però una differenza: là le mosse si
sceglievano a caso, mentre qui le sceglie l'agente secondo le sue abitudini, e
quindi la media dice quanto vale la posizione per lui.

I metodi **Monte Carlo** fanno questo, e il nome, che sembra difficile, non
nasconde nient'altro. L'agente gioca una partita dall'inizio alla fine; poi la
ripercorre all'indietro con la matita e, per ogni situazione attraversata,
annota sul suo quaderno quanti punti ha raccolto da lì in avanti. Dopo molte
partite il quaderno dà la stima del valore di ogni situazione: basta fare la
media delle righe che riguardano la stessa situazione.

Una partita, però, può passare due volte per la stessa situazione, e in quel
caso lascia due righe sul quaderno. Bisogna tenerle tutte e due, o solo la
prima? Tenerle tutte permette di sfruttare ogni riga scritta; d'altra parte, le
partite che girano in tondo lasciano molte righe ciascuna, e quindi finiscono
per pesare più delle altre. Per questo, finché le partite sono poche, i due
modi di fare la media non danno lo stesso numero.

Quanto ci si possa fidare di una media dipende da quante partite ci sono dietro,
e la regola è meno favorevole di quanto si spererebbe: per dimezzare
l'oscillazione della media servono quattro volte le partite. Il motivo è che
l'oscillazione si divide per la radice quadrata del numero di partite, e la
radice di quattro è due. Con cento partite, ad esempio, la media oscilla ancora
parecchio, e per ridurre l'oscillazione alla metà ne servono quattrocento, non
duecento.

Nessuna riga del quaderno dipende da un'altra stima: ciascuna è la somma dei
punti che quella partita ha effettivamente raccolto. [Non servono né la mappa né
formule sull'ambiente, ma solo partite giocate e una media]{.pt-matita}. Il
limite del metodo si vede subito: prima di poter scrivere qualsiasi cosa sul
quaderno bisogna arrivare alla fine della partita.

`````

`````{tab} Superiore

Ogni passaggio di un episodio per lo stato $s$ si chiama **visita** a $s$. Il
metodo **a prima visita** (*first-visit*) stima $V^\pi(s)$ come la media dei
ritorni che seguono la *prima* visita a $s$ in ciascun episodio; il metodo **a
ogni visita** (*every-visit*) fa la media dei ritorni che seguono *tutte* le
visite. In entrambi i casi la stima è

$$
V(s) \;=\; \frac{1}{|\mathcal{T}(s)|} \sum_{t \in \mathcal{T}(s)} G_t ,
$$

dove $\mathcal{T}(s)$ è l'insieme degli istanti in cui $s$ è stato visitato
(nella variante a prima visita, solo le prime visite). Come nel caso dei bandit,
la media si calcola in forma incrementale. Se al posto di $1/n$ si usa un passo
costante $\alpha$, l'aggiornamento diventa $V(S_t) \leftarrow V(S_t) +
\alpha\,[\,G_t - V(S_t)\,]$, e si applica a fine episodio per ogni visita
contata. Questo metodo, detto *constant-α MC*, ha la stessa forma
dell'aggiornamento TD, con il ritorno intero $G_t$ come bersaglio.

La variante a prima visita si giustifica immediatamente. I ritorni raccolti, uno
per episodio, sono variabili aleatorie indipendenti e identicamente distribuite,
con media $V^\pi(s)$ e varianza finita; ne segue che [per la legge dei grandi
numeri la media converge al valore vero]{.pt-matita}, e che con $n$ ritorni
mediati l'errore standard decresce come $1/\sqrt{n}$. Inoltre la stima è non
distorta, qualunque sia il numero di episodi.

La variante a ogni visita, invece, è distorta per $n$ finito, e la spiegazione
che viene spontanea è sbagliata. La distorsione non dipende dal fatto che i
ritorni di uno stesso episodio sono correlati: una media di variabili correlate,
purché in numero fissato e con la stessa media marginale, resta non distorta. In
altri termini, la correlazione modifica la varianza, ma non il valore atteso.

La distorsione nasce piuttosto dal fatto che il denominatore è aleatorio. Il
numero di visite non è fissato in anticipo ed è correlato con il numeratore: un
episodio che passa molte volte per lo stesso stato contribuisce con molti
ritorni, e questi ritorni non sono un campione qualunque di quelli possibili. Si
tratta del caso classico dello stimatore di rapporto, in cui il valore atteso
del rapporto non coincide con il rapporto dei valori attesi.

Consideriamo un esempio minimo: uno stato non terminale che torna su sé stesso
con probabilità $p$ e altrimenti termina, con ricompensa $+1$ a ogni passo e
$\gamma = 1$, quindi $V = 1/(1-p)$. Un episodio di $T$ passi attraversa lo stato
$T$ volte, con ritorni $T, T-1, \dots, 1$. Su un solo episodio la stima a ogni
visita è la media di questi ritorni, $(T+1)/2$; poiché $\mathbb{E}[T] =
1/(1-p)$, il suo valore atteso $(V+1)/2$ sta sotto $V$ di $p/\big(2(1-p)\big)$.
A prima visita, al contrario, la stima è $T$, e il suo valore atteso è $V$.

In questo esempio la distorsione è per difetto. Si noti che i due valori
calcolati sulle tre partite di «Tre partite, coi numeri» non mostrano la
distorsione: gli episodi estratti sono appena tre, e i due valori possono
differire anche solo per effetto del caso. La distorsione svanisce al crescere
del numero di episodi, e la variante a ogni visita si presta meglio a essere
estesa al caso in cui la tabella dei valori, una voce per stato, è sostituita da
una rete neurale {cite}`sutton2018reinforcement`.

Osserviamo infine che qui non c'è bootstrapping: il bersaglio dell'aggiornamento
è il ritorno osservato, e non una stima costruita a partire da altre stime. Di
conseguenza ogni stato si stima separatamente, e la sua stima non dipende da
quelle degli altri stati.

`````

## Che cosa cambia rispetto alla programmazione dinamica

Il procedimento della sezione sugli MDP, che calcola i valori aggiornando più
volte tutti gli stati con la mappa a disposizione, è quello che Bellman chiamò
programmazione dinamica. Il nome comprende i due algoritmi di quella sezione,
la value iteration e la policy iteration, e non ha niente a che fare con la
scrittura di programmi per il computer: per Bellman «programmazione» voleva
dire pianificazione.

[La differenza fra la programmazione dinamica e Monte Carlo riguarda
l'informazione necessaria più che l'efficienza]{.pt-matita}. La programmazione
dinamica guarda un solo passo in avanti, ma in tutte le direzioni: per calcolare
il valore di una casella considera tutte le caselle in cui la mossa potrebbe
portare, e dà a ciascuna un peso pari alla sua probabilità. Poiché le servono
quei pesi, deve conoscere le probabilità di transizione; in compenso non deve
stimarle dai dati.

Monte Carlo, al contrario, guarda in una sola direzione, ma fino in fondo: segue
la partita realmente giocata, dall'inizio alla fine dell'episodio, e ignora le
strade non percorse. Non ha bisogno di sapere nulla dell'ambiente, ma deve fare
i conti con la varianza, cioè con la dispersione dei ritorni attorno alla loro
media. Il ritorno di una partita è infatti la somma di molte ricompense,
ciascuna influenzata dal caso, e due partite giocate a partire dallo stesso
stato danno ritorni diversi.

Da questa differenza discendono tre conseguenze pratiche.

- Monte Carlo funziona anche quando l'ambiente è un simulatore, oppure una
  scatola nera, di cui si vede che cosa entra e che cosa esce ma non come
  funziona all'interno: basta poterci giocare, senza saperlo descrivere.
  Scrivere un programma che simula un gioco, infatti, è spesso molto più facile
  che compilare, mossa per mossa, l'elenco completo degli stati in cui quel
  gioco può portare, con tutte le probabilità.
- Il costo della stima di un singolo stato non dipende dal numero totale degli
  stati. Se interessa il valore di poche posizioni, si giocano partite a partire
  da quelle, senza passare in rassegna tutte le altre come fa la programmazione
  dinamica.
- Gli errori non si propagano. La stima del valore di una casella deriva solo
  dalle partite giocate, e nessun'altra casella la usa per calcolare la propria:
  una stima sbagliata resta circoscritta a quella casella e non si trasmette
  alle vicine.

## Tre partite, coi numeri

Riprendiamo il mondo a tre caselle della {numref}`fig-mdp`, quello in cui salire
non cambia il punteggio, restare fermi o tornare indietro tolgono $1$ e arrivare
all'obiettivo dà $10$. Il fattore di sconto è lo stesso di prima, $0{,}9$: una
ricompensa che arriva un passo più tardi conta per nove decimi del suo valore.

Questa volta, però, supponiamo di non sapere dove porta ogni mossa. L'agente si
limita a giocare, seguendo una strategia che di solito sale verso l'obiettivo ma
ogni tanto esita. Ecco tre sue partite, con le ricompense ottenute lungo il
percorso.

1. $s_0 \xrightarrow{\,0\,} s_1 \xrightarrow{\,+10\,} s_2$
2. $s_0 \xrightarrow{\,-1\,} s_0 \xrightarrow{\,0\,} s_1 \xrightarrow{\,+10\,} s_2$
3. $s_0 \xrightarrow{\,0\,} s_1 \xrightarrow{\,-1\,} s_0 \xrightarrow{\,0\,}
s_1 \xrightarrow{\,+10\,} s_2$

Ogni riga si legge da sinistra a destra, e il numero sopra la freccia è la
ricompensa che si ottiene facendo quel passo, con il suo segno ($+10$ indica
dieci punti guadagnati, $-1$ un punto perso). Nella prima partita, ad esempio,
da $s_0$ si sale a $s_1$ senza ottenere nulla, e da $s_1$ si arriva
all'obiettivo ottenendo $+10$.

`````{tab} Elementare

Conviene contare i punti raccolti all'indietro, partendo dall'obiettivo: lì il
totale è $0$, perché dopo l'arrivo non c'è più niente da raccogliere; poi, a
ogni passo indietro, si moltiplica per $0{,}9$ il totale che si aveva e gli si
aggiunge la ricompensa di quel passo.

Cominciamo dalla prima partita, che è la più corta. Da $s_1$ si arriva
all'obiettivo ottenendo $10$, e dopo l'obiettivo il totale è $0$, quindi da
$s_1$ in avanti si sono raccolti $10 + 0{,}9 \times 0 = 10$. Da $s_0$, un passo
prima, non si ottiene nulla e si finisce in una casella da cui si raccolgono
$10$ punti, quindi $0 + 0{,}9 \times 10 = 9$.

Passiamo alla seconda partita. Dall'ultimo passaggio per $s_1$ mancava solo il
premio, quindi il totale è $10$. Dal passaggio per $s_0$ subito precedente il
passo non dà nulla e porta in una casella da cui si raccolgono $10$ punti,
quindi $0 + 0{,}9 \times 10 = 9$. Dal primo passaggio per $s_0$ il passo dà
$-1$ e lascia l'agente in $s_0$, da cui si raccolgono $9$ punti, quindi
$-1 + 0{,}9 \times 9 = 7{,}1$.

La terza partita è più lunga, ma il calcolo si fa allo stesso modo, sempre
partendo dalla fine. Dall'ultimo passaggio per $s_1$ si raccolgono $10$ punti,
e da quello per $s_0$ che lo precede $0 + 0{,}9 \times 10 = 9$. Dal passaggio
per $s_1$ ancora precedente il passo dà $-1$ e porta in una casella da cui si
raccolgono $9$ punti, quindi $-1 + 0{,}9 \times 9 = 7{,}1$. Infine dal primo
passaggio per $s_0$ il passo non dà nulla e porta in $s_1$, da cui si
raccolgono $7{,}1$ punti, quindi $0 + 0{,}9 \times 7{,}1 = 6{,}39$.

| partita | raccolto da $s_0$ in avanti | raccolto da $s_1$ in avanti |
|:--|:--|:--|
| 1 | $9$ | $10$ |
| 2 | $7{,}1$ la prima volta, $9$ la seconda | $10$ |
| 3 | $6{,}39$ la prima volta, $9$ la seconda | $7{,}1$ la prima volta, $10$ la seconda |

Resta da fare la media, e ci sono due modi di farla. Il primo conta una sola
riga per partita, quella della prima volta che si è passati da quella casella, e
si chiama *a prima visita*. Per $s_0$ si fa la media di $9$, $7{,}1$ e $6{,}39$,
cioè $22{,}49 : 3 = 7{,}4966\ldots$; per $s_1$ la media di $10$, $10$ e $7{,}1$,
cioè $27{,}1 : 3 = 9{,}0333\ldots$.

Il secondo modo conta tutte le righe, compresi i passaggi successivi al primo, e
si chiama *a ogni visita*. Per $s_0$ i numeri diventano cinque ($9 + 7{,}1 + 9 +
6{,}39 + 9 = 40{,}49$, che diviso $5$ dà $8{,}098$) e per $s_1$ diventano
quattro ($10 + 10 + 7{,}1 + 10 = 37{,}1$, che diviso $4$ dà $9{,}275$).
Arrotondati alla seconda cifra decimale, i valori sono $7{,}50$ e $9{,}03$ nel
primo modo, $8{,}10$ e $9{,}28$ nel secondo, ma i numeri esatti sono quelli del
calcolo.

`````

`````{tab} Superiore

I ritorni si calcolano in modo efficiente procedendo all'indietro dalla fine
dell'episodio: a ogni passo si applica $G \leftarrow r + \gamma\,G$. Nel secondo
episodio, ad esempio, dall'ultimo $s_1$ il ritorno è $10$, dal secondo $s_0$ è
$0 + 0{,}9 \times 10 = 9$ e dal primo $s_0$ è $-1 + 0{,}9 \times 9 = 7{,}1$.

| episodio | ritorni osservati |
|:--|:--|
| 1 | $G(s_0) = 9$; $G(s_1) = 10$ |
| 2 | $G(s_0) = 7{,}1$, poi $G(s_0) = 9$; $G(s_1) = 10$ |
| 3 | $G(s_0) = 6{,}39$, poi $G(s_0) = 9$; $G(s_1) = 7{,}1$, poi $G(s_1) = 10$ |

Si passa quindi alla media. A prima visita si conta un solo ritorno per
episodio:

$$
V(s_0) = \frac{9 + 7{,}1 + 6{,}39}{3} = \frac{22{,}49}{3} \simeq 7{,}50,
\qquad
V(s_1) = \frac{10 + 10 + 7{,}1}{3} = \frac{27{,}1}{3} \simeq 9{,}03 .
$$

A ogni visita entrano nella media tutti i ritorni, cinque per $s_0$ e quattro
per $s_1$:

$$
V(s_0) = \frac{9 + 7{,}1 + 9 + 6{,}39 + 9}{5} = 8{,}098,
\qquad
V(s_1) = \frac{10 + 10 + 7{,}1 + 10}{4} = 9{,}275 .
$$

`````

Gli stessi dati danno dunque due stime diverse per ogni casella. Sono entrambe
legittime, perché i due metodi stimano la stessa grandezza, e nella pratica si
usano tutti e due.

Il metodo a prima visita è il più facile da giustificare. Ogni partita
contribuisce con un solo numero, le partite non si influenzano fra loro, e la
media di numeri indipendenti, estratti tutti dalla stessa distribuzione, si
avvicina al valore vero man mano che le partite aumentano. Il metodo a ogni
visita conta anche i passaggi successivi al primo, quindi scarta meno dati, e
non obbliga a registrare dove si è già passati. [Con molte partite la scelta
non cambia il risultato, perché entrambi i metodi convergono al valore
vero]{.pt-matita}.

Tutte e quattro le stime, però, sono inferiori ai valori che la sezione sugli
MDP aveva calcolato per lo stesso mondo, cioè $9$ per $s_0$ e $10$ per $s_1$. Là
si calcolava il valore della strategia migliore possibile, mentre qui si stima
il valore della strategia che ha giocato davvero, esitazioni comprese. Le due
domande sono diverse, e il valore vero di una strategia qualsiasi non supera mai
quello della strategia migliore.

Questo però vale per i valori veri. Le medie calcolate su tre partite possono
sbagliare in tutti e due i versi, anche verso l'alto, perché si avvicinano al
valore vero solo quando i casi mediati sono molti.

```python
gamma = 0.9

# Ogni episodio è una lista di (stato, ricompensa incassata subito dopo).
episodi = [
    [("s0", 0.0), ("s1", 10.0)],
    [("s0", -1.0), ("s0", 0.0), ("s1", 10.0)],
    [("s0", 0.0), ("s1", -1.0), ("s0", 0.0), ("s1", 10.0)],
]

def ritorni(episodio):
    """Ritorni G_t, calcolati all'indietro: G <- r + gamma * G."""
    G, fuori = 0.0, []
    for stato, r in reversed(episodio):
        G = r + gamma * G
        fuori.append((stato, G))
    return list(reversed(fuori))

def monte_carlo(episodi, prima_visita=True):
    somma, conteggio = {}, {}
    for episodio in episodi:
        visti = set()
        for stato, G in ritorni(episodio):
            if prima_visita and stato in visti:
                continue           # a prima visita: le repliche non contano
            visti.add(stato)
            somma[stato] = somma.get(stato, 0.0) + G
            conteggio[stato] = conteggio.get(stato, 0) + 1
    return {s: somma[s] / conteggio[s] for s in somma}

print(monte_carlo(episodi, prima_visita=True))
print(monte_carlo(episodi, prima_visita=False))
```

```text
{'s0': 7.496666666666667, 's1': 9.033333333333333}
{'s0': 8.098, 's1': 9.275}
```

Osserviamo che nessuna parte del codice conosce l'ambiente: il programma legge
una lista di partite già giocate, mentre la programmazione dinamica avrebbe
bisogno di $P$ e di $r$.

## Dalla valutazione al controllo

Stimare quanto vale una strategia è metà del lavoro. L'altra metà, il
**controllo** (*control*), consiste nel trovare una strategia migliore. A
questo scopo si riprende lo schema della policy iteration della sezione sugli
MDP: si valuta la strategia, poi in ogni stato si sceglie la mossa che ha il
valore stimato più alto, e si ricomincia con la strategia nuova. Il passo
intermedio rende la strategia *greedy*, cioè avida: in ogni stato sceglie
l'opzione che al momento sembra la migliore.

Senza la mappa, però, cambiano due cose. In primo luogo i valori degli stati non
bastano più per scegliere: per confrontare le mosse bisognerebbe sapere dove
porta ciascuna, e questa è l'informazione che manca. Si stimano allora
direttamente i valori delle mosse, cioè la funzione $Q^\pi(s,a)$ della sezione
sugli MDP. In secondo luogo, [il valore di una mossa si può stimare soltanto se
quella mossa viene giocata]{.pt-matita}.

`````{tab} Elementare

Qui si nasconde una trappola. Se l'agente, dopo aver imparato che una certa
mossa è buona, gioca sempre quella, smette di provare le altre e non scoprirà
mai che una di esse era migliore: la media della mossa trascurata resterà per
sempre quella, sbagliata, del primo tentativo. Sul quaderno delle medie, in
altre parole, c'è una colonna che non si aggiorna più.

Per questo un agente Monte Carlo che vuole *migliorare* la propria strategia, e
non solo misurarla, deve continuare a giocare anche mosse che non ritiene le
migliori. È lo stesso dilemma fra esplorare e sfruttare che la {doc}`sezione sui
bandit <banditi>` aveva isolato, e qui si presenta nella forma più netta: senza
esplorazione il metodo non riceve i dati che gli servirebbero.

Per continuare a provare le altre mosse ci sono due modi. Uno è cominciare ogni
partita da una situazione e da una mossa estratte a sorte, in modo che prima o
poi tutte le combinazioni vengano provate: sono i cosiddetti **inizi
esplorativi** (*exploring starts*). Negli scacchi si può fare, perché basta
disporre i pezzi come si vuole; con un'automobile o con un impianto no, perché
ogni giornata parte dalla situazione in cui ci si trova, e non la si può
scegliere a piacere.

L'altro modo si può usare ovunque: riservare una quota delle mosse alla scelta
casuale. Ad esempio, nove volte su dieci si gioca la mossa che il quaderno
indica come migliore, e una volta su dieci una mossa qualsiasi, anche quella che
sembra sciocca.

Questa quota ha un costo: un giocatore che sceglie a caso una mossa su dieci non
giocherà mai la partita perfetta. Al massimo diventa il migliore fra i giocatori
che ogni tanto scelgono a caso, e questo giocatore resta peggiore del migliore
in assoluto. D'altra parte, se smettesse di scegliere a caso tornerebbe al punto
di partenza, senza informazioni sulle mosse che non prova. Una via d'uscita
esiste: usare le partite giocate da qualcuno che sceglie a caso per giudicare un
giocatore che invece non sceglie mai a caso.

`````

`````{tab} Superiore

La funzione $Q^\pi(s,a)$ si può stimare solo per le coppie $(s,a)$ che compaiono
nei dati, e una policy deterministica ne genera una sola per stato. A questo
problema ci sono due rimedi classici.

Il primo è l'ipotesi degli **inizi esplorativi** (*exploring starts*): ogni
episodio comincia da una coppia $(s,a)$ estratta a caso, e ogni coppia ha
probabilità non nulla di essere estratta. L'ipotesi è comoda in teoria, ma quasi
sempre inapplicabile, perché richiede di poter collocare l'agente in qualunque
stato si voglia.

Anche dove l'ipotesi è applicabile, la teoria è meno solida di quanto sembri. È
facile vedere che l'alternanza fra valutazione e miglioramento, eseguita
episodio per episodio, non può fermarsi su una policy subottima: se si fermasse,
i valori tenderebbero a quelli di quella policy, e il passo di miglioramento la
cambierebbe. Ma nulla garantisce che l'alternanza si fermi.

Sutton e Barto indicano la convergenza di questo metodo come una delle questioni
teoriche aperte più importanti della materia {cite}`sutton2018reinforcement`, e
la risposta dipende da come si estraggono le coppie iniziali. Se le si sceglie
in modo arbitrario, purché ogni coppia ricorra infinite volte, esiste un
controesempio in cui l'alternanza non converge {cite}`bertsekas1996neuro`; se
invece il ritorno è scontato e ogni coppia apre gli episodi con la stessa
frequenza, la convergenza all'ottimo è dimostrata
{cite}`tsitsiklis2002convergence`. Risultati successivi coprono il caso non
scontato del cammino minimo stocastico {cite}`liu2021convergence` e gli MDP in
cui la policy ottima non ripassa per uno stesso stato, fra cui gli ambienti
deterministici a episodi {cite}`wang2022convergence`. Nel caso generale la
domanda resta aperta.

Il secondo rimedio, applicabile in pratica, è limitarsi a policy
**$\varepsilon$-soft**, cioè con $\pi(a\mid s) \ge \varepsilon/|\mathcal{A}|$
per ogni azione; il caso tipico è la $\varepsilon$-greedy già vista con i
bandit. Il *policy improvement theorem* continua a valere se ristretto a questa
classe, quindi l'alternanza fra valutazione e miglioramento converge, ma
converge alla migliore policy $\varepsilon$-soft, e non alla migliore in
assoluto {cite}`sutton2018reinforcement`.

Si tratta di una rinuncia reale all'ottimo, e la via d'uscita consiste nel
separare la policy che genera i dati da quella che si sta valutando.

`````

## Imparare da una policy e giudicarne un'altra

In gioco ci sono due strategie: quella che vogliamo valutare e quella che ha
effettivamente giocato le partite di cui disponiamo. Se coincidono, cioè se
l'agente impara dalle proprie partite, si lavora **on-policy**, come in tutti i
metodi visti finora. Se sono diverse si lavora **off-policy**, "fuori dalla
propria strategia". È questo il caso interessante, perché permette di
imparare, ad esempio, da un archivio di partite giocate da altri, da un
programma di controllo già esistente, da un esperto umano, oppure da una
versione precedente dell'agente stesso.

`````{tab} Elementare

Su uno scaffale del circolo ci sono cento fogli di partita, tutti dello stesso
socio, uno che davanti a due mosse buone lancia una monetina per scegliere. Vuoi
sapere quali risultati otterrebbe un altro giocatore, uno deciso, che sa sempre
quale mossa vuole e che lì non ha mai giocato. In quell'archivio, però, le
partite che lui avrebbe giocato sono poche, e la media dei cento fogli misura il
socio della monetina, non lui.

Allora si esaminano i fogli uno per uno, e accanto a ciascuno si scrive quanto
deve contare. Conta molto una partita che il giocatore deciso avrebbe giocato
spesso e il socio di rado: nell'archivio compare molto meno spesso di quanto la
giocherebbe lui, e il peso deve compensare questa scarsità. Conta poco o
niente, invece, una partita tipica del socio che l'altro non giocherebbe mai.
Il numero scritto accanto al foglio si chiama **peso**, ed è il rapporto fra la
probabilità di quella sequenza di mosse per il giocatore deciso e la sua
probabilità per il socio. In inglese il metodo si chiama *importance sampling*:
si campiona tenendo conto di quanto pesa ogni caso. Una mossa che il socio non
ha mai provato non compare in nessun foglio, e nessun peso può inventarla.

Sul foglio, però, non ci sono solo le decisioni dei giocatori. Il dado che
rotola, la carta che esce, l'errore dell'avversario hanno la stessa probabilità
chiunque abbia scelto le mosse, il socio o il giocatore deciso: nel rapporto
compaiono quindi sia sopra sia sotto, e si cancellano. [Nel peso resta la sola
parte scelta dai giocatori, e per questo non serve sapere niente di come
funziona il gioco]{.pt-matita}.

Prendi un foglio di tre mosse. Il socio sceglieva fra due mosse lanciando la
monetina, il giocatore deciso sa sempre quale mossa vuole, e tutte e tre le
volte la monetina ha scelto la sua. Il giocatore deciso avrebbe giocato quella
partita sempre, una volta su una; il socio ci è arrivato per fortuna, con
probabilità di una su due a ogni mossa, quindi $\frac12 \times \frac12 \times
\frac12 = \frac18$, una volta su otto. Il peso è $1$ diviso $\frac18$, cioè $8$:
quel foglio conta otto volte tanto.

Se invece, a metà foglio, la monetina ha scelto una mossa che il giocatore
deciso non farebbe mai, da quel punto in poi la partita non è più una delle sue.
Le righe scritte prima di quella mossa si scartano, perché ciascuna conta i
punti fino alla fine della partita, compresi quelli arrivati dopo quella mossa,
che lui non avrebbe mai ottenuto. Le righe scritte dopo, invece, si conservano:
cominciano quando quella mossa è già alle spalle, e da lì in avanti la partita
può ancora essere una delle sue.

Poiché il peso si ottiene moltiplicando un fattore per ogni mossa, bastano poche
mosse perché i pesi diventino minuscoli o enormi: sui fogli corti il metodo
funziona, su quelli lunghi diventa inaffidabile.

Con pesi così variabili conta anche il modo in cui fai la media. Su
dieci fogli, ad esempio, uno pesa otto e nove pesano zero. Se sommi i punti
pesati e dividi per dieci, cioè per il numero di fogli che hai, il risultato
dipende tutto da quell'unico foglio; e se il suo peso fosse mille invece di
otto, il risultato sarebbe cento volte i punti di quella partita. Se invece
dividi per la somma dei pesi, che è otto, il risultato cade per forza fra il
punteggio peggiore e il migliore che hai letto.

Il primo modo dà in media il valore giusto già con pochi fogli, ma quell’«in
media» può nascondere oscillazioni enormi. Il secondo sbaglia un po’, ma resta
sempre entro limiti ragionevoli, e per questo si sceglie quasi sempre.

`````

`````{tab} Superiore

Nelle formule la policy da valutare si indica con $\pi$ (*target policy*) e
quella che ha generato i dati con $b$ (*behavior policy*, policy di
comportamento).

La condizione da imporre si chiama **copertura** (*coverage*): $\pi(a\mid
s) > 0$ deve implicare $b(a\mid s) > 0$. Ne segue che $b$ deve essere stocastica
dove differisce da $\pi$, mentre $\pi$ può essere deterministica; quest'ultimo è
il caso che interessa nel controllo, dove $\pi$ è la greedy.

Il peso è il **rapporto di importance sampling**. Sotto una policy, la
probabilità della traiettoria $A_t, S_{t+1}, \dots, S_T$ è il prodotto dei
termini $\pi(A_k\mid S_k)\,P(S_{k+1}\mid S_k, A_k)$, dove $T$ è l'istante in
cui termina l'episodio che contiene $t$. Nel rapporto fra le probabilità
sotto le due policy accade ciò che rende il metodo praticabile:

$$
\rho_{t:T-1}
= \prod_{k=t}^{T-1} \frac{\pi(A_k\mid S_k)\,P(S_{k+1}\mid S_k,A_k)}
                          {b(A_k\mid S_k)\,P(S_{k+1}\mid S_k,A_k)}
= \prod_{k=t}^{T-1} \frac{\pi(A_k\mid S_k)}{b(A_k\mid S_k)} .
$$

Le probabilità di transizione si cancellano, perché compaiono identiche al
numeratore e al denominatore. Il fattore di correzione, quindi, [non dipende
dall'MDP, che non conosciamo, ma solo dalle due policy e dalle azioni
osservate]{.pt-matita}, ed è per questo che l'apprendimento off-policy è
possibile senza modello.

Il peso realizza un cambio di misura. Dette $P_b(\tau)$ e $P_\pi(\tau)$ le
probabilità di una traiettoria $\tau$ da $S_t = s$ in poi sotto le due policy,
per definizione del rapporto vale $P_\pi(\tau) = \rho(\tau)\, P_b(\tau)$, e
quindi

$$
\mathbb{E}_b\big[\rho_{t:T-1}\,G_t \mid S_t = s\big]
= \sum_\tau P_b(\tau)\,\rho(\tau)\,G(\tau)
= \sum_\tau P_\pi(\tau)\,G(\tau) = V^\pi(s).
$$

La copertura serve proprio in questo passaggio: se $\pi$ assegnasse probabilità
positiva a traiettorie che $b$ non genera mai, la prima somma ne trascurerebbe
una parte e non sarebbe più uguale a $V^\pi(s)$. Anche il pedice del valore
atteso è essenziale, perché indica che l'attesa è calcolata sulle traiettorie
generate da $b$.

Su questa identità si costruiscono due stimatori. L’**importance sampling
ordinario** fa la media semplice dei ritorni pesati; quello **pesato** divide
per la somma dei pesi, e per convenzione vale zero quando i pesi sono tutti
nulli:

$$
V_{\text{ord}}(s) = \frac{\sum_{t\in\mathcal{T}(s)}
\rho_{t:T-1}\,G_t}{|\mathcal{T}(s)|},
\qquad
V_{\text{pes}}(s) = \frac{\sum_{t\in\mathcal{T}(s)} \rho_{t:T-1}\,G_t}
                          {\sum_{t\in\mathcal{T}(s)} \rho_{t:T-1}} .
$$

Il compromesso fra i due stimatori è una lezione statistica che vale anche fuori
dal reinforcement learning, e lo enunciamo nella variante a prima visita. Lo
stimatore ordinario è non distorto, ma la sua varianza può essere illimitata,
perché un rapporto può valere dieci o mille e moltiplicare per quella cifra un
singolo ritorno. Lo stimatore pesato è distorto (la distorsione svanisce al
crescere dei campioni), ma il peso relativo di un singolo ritorno non supera mai
$1$; inoltre, purché i ritorni siano limitati, la sua varianza converge a zero
anche quando quella dei rapporti è infinita, come hanno mostrato Precup, Sutton
e Dasgupta {cite}`precup2001off`.

Nella variante a ogni visita, invece, sono distorti tutti e due, per la ragione
già vista, cioè il denominatore aleatorio. In pratica si preferisce quasi sempre
lo stimatore pesato {cite}`sutton2018reinforcement`.

Un piccolo esempio rende concreto il valore del peso. Supponiamo che $b$ scelga
fra due azioni lanciando una moneta ($b(a\mid s) = 0{,}5$ per entrambe) e che
$\pi$ sia deterministica. Un episodio di tre mosse in cui $b$ ha scelto per
caso, ogni volta, l'azione che avrebbe scelto anche $\pi$ ha peso

$$
\rho = \frac{1}{0{,}5}\cdot\frac{1}{0{,}5}\cdot\frac{1}{0{,}5} = 8 .
$$

Sotto $\pi$ quella traiettoria è otto volte più probabile che sotto $b$, e
quindi nella stima conta otto volte tanto. Se invece a un certo punto $b$ ha
scelto un'azione che $\pi$ non sceglierebbe mai, ogni prodotto che contiene
quell'azione vale $0$. Escono così dalla stima le visite che precedono
quell'azione, mentre quelle successive continuano a contare, perché il loro
prodotto comincia più tardi.

L'esempio mostra anche il difetto del metodo: bastano poche mosse perché i pesi
diventino minuscoli o enormi. Per questo la stima off-policy su traiettorie
lunghe è fragile.

`````

Pesare in questo modo le partite giocate da un'altra strategia è uno degli
strumenti che il reinforcement learning riprende più spesso, e ricompare in tre
contesti diversi.

```{admonition} Dove ritorna
:class: seealso
- Nel PPO (*Proximal Policy Optimization*), uno degli algoritmi più usati,
  costruito nella {doc}`sezione sul gradiente di
  policy </DeepReinforcementLearning/policy-gradient>`, il peso è il rapporto
  fra le probabilità con cui la strategia nuova e quella che ha raccolto i dati
  avrebbero giocato la stessa mossa. È lo stesso rapporto dell'importance
  sampling, calcolato su una mossa sola invece che sull'intera partita. Poiché
  questo rapporto può esplodere, PPO ne limita l'effetto con una fascia: se il
  peso esce dalla fascia dal lato che spingerebbe troppo l'aggiornamento, conta
  soltanto quanto il valore al bordo (lo si «tosa», in inglese *clipping*).
- Nell’offline RL, cioè nell'apprendimento da un archivio di partite senza la
  possibilità di giocarne altre, l'archivio è l'unica fonte di dati. La
  condizione di copertura (l'archivio deve contenere tutto ciò che la strategia
  da valutare potrebbe fare) diventa quindi il problema centrale della
  {doc}`sezione sull'offline RL </DeepReinforcementLearning/offline-rl>`, dove
  prende il nome di *supporto* dei dati.
- Nell’RLHF (*Reinforcement Learning from Human Feedback*) gli assistenti
  conversazionali imparano dai giudizi delle persone su quale di due risposte
  sia migliore. Il modello linguistico che si sta addestrando si allontana passo
  dopo passo da quello che aveva prodotto le risposte giudicate. È la stessa
  divergenza fra chi ha giocato e chi viene valutato, e per tenerla sotto
  controllo si usano lo stesso rapporto e una regola in più: il modello viene
  penalizzato tanto più quanto più le sue risposte si allontanano da quelle del
  modello di partenza, in modo che non possa cambiare troppo in fretta. Il
  meccanismo è descritto nella {doc}`sezione sul
  post-training </Transformers/post-training>`.
```

## Il ponte verso le differenze temporali

Restano due difetti, e le {doc}`differenze temporali <q-learning>` nascono per
risolverli.

Il primo è che un metodo Monte Carlo non aggiorna nessuna stima finché
l'episodio non termina: per questo non si può
applicare ai compiti continui (un impianto che non si spegne mai, un agente che
non muore), e diventa lento quando gli episodi sono lunghi.

Il secondo è che le stime oscillano molto. Il ritorno di una singola partita è
infatti la somma di molte ricompense, ognuna con la sua parte di casualità: in
media è corretto, ma un singolo ritorno può cadere molto lontano dal valore
vero, e servono molti episodi perché la media si stabilizzi. In altri termini,
la varianza è alta.

L'idea che risolve entrambi i difetti è usare, al posto del ritorno effettivo,
la ricompensa del passo successivo più la stima già disponibile del valore dello
stato in cui si arriva. In questo modo l'aggiornamento avviene subito, e al
posto di una somma rumorosa di molti termini si usano un solo termine osservato
e una stima. Usare una propria stima per aggiornarne un'altra si chiama
**bootstrapping**, alla lettera «tirarsi su per i tiranti degli stivali». È
l'immagine già incontrata con il
{doc}`bootstrap </MachineLearning/il-bootstrap>` della statistica, cioè riuscire
da soli dove servirebbe un aiuto esterno.

Il bootstrapping, però, ha un costo: la stima usata come bersaglio può contenere
un errore, e allora la correzione spinge nella direzione sbagliata. Questo
errore non è casuale: finché le stime non si stabilizzano, ha un verso preciso.
Se ad esempio tutti gli stati partono da zero e il loro valore vero è più alto,
ogni bersaglio costruito su quelle stime è più basso del vero, e ogni correzione
spinge verso il basso più di quanto dovrebbe. Un errore che ha un verso non si
cancella facendo la media di molte correzioni, e prende il nome di
**distorsione** (*bias*).

In definitiva, [è questo il compromesso che si accetta non aspettando la fine:
stime molto più stabili, ma basate su un bersaglio che potrebbe non essere
quello giusto]{.pt-matita}. Da questa idea nasce l'apprendimento per
**differenze temporali** (*temporal-difference learning*), abbreviato di
solito in TD.

Le tre famiglie si confrontano allora su tre domande:

| | quanto guarda avanti | serve la mappa dell'ambiente? | si corregge appoggiandosi alle proprie stime (*bootstrapping*) |
|:--|:--|:--|:--|
| Programmazione dinamica | un passo, su tutte le caselle in cui si può finire | sì | sì |
| Monte Carlo | fino alla fine, su una partita sola | no | no |
| Differenze temporali | un passo, su una partita sola | no | sì |

Nel confronto manca una famiglia intermedia, che non guarda avanti né di un
passo solo né fino alla fine, ma di $n$ passi: due, o tre, o dieci. Al crescere
di $n$ si passa dalle differenze temporali pure al Monte Carlo puro. La sezione
sulle differenze temporali tratta questa famiglia con i ritorni a $n$ passi e le
tracce di eleggibilità.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un metodo Monte Carlo stima quanto vale una situazione nel modo più diretto
  possibile: si giocano molte partite intere e, per ogni situazione
  attraversata, si annota sul quaderno quanto si è raccolto da lì in avanti. Il
  valore è la media di quelle righe. Non serve la mappa dell'ambiente, ma solo
  partite giocate fino in fondo.
- Rispetto alla programmazione dinamica della sezione sugli MDP cambia ciò che
  bisogna sapere. La programmazione dinamica guarda un passo avanti in tutte le
  direzioni possibili e richiede la mappa dell'ambiente; Monte Carlo guarda in
  una sola direzione, ma fino in fondo, e non richiede alcuna conoscenza
  dell'ambiente: basta saper giocare, senza saper descrivere il gioco. Se
  interessano poche situazioni, si giocano partite solo a partire da quelle,
  senza passare in rassegna tutte le altre.
- La media si può fare in due modi: contando una sola riga per partita (quella
  della prima volta che si è passati di lì) oppure contando tutte le righe,
  compresi i passaggi successivi. I due modi danno numeri un po’ diversi, sono
  entrambi legittimi e, con molte partite, arrivano allo stesso valore.
- Ogni situazione si valuta separatamente, sulle partite giocate: una stima
  sbagliata non si trasmette alle caselle vicine, perché nessuna la usa per
  calcolare la propria. I limiti del metodo sono due: i numeri oscillano
  parecchio (una partita sola è la somma di molti colpi di fortuna) e non si
  scrive niente finché la partita non è finita.
- Per migliorare la strategia, e non solo misurarla, l'agente deve continuare a
  giocare anche mosse che non ritiene le migliori: se smette di provarle, la
  loro colonna del quaderno resta per sempre ferma alla stima sbagliata del
  primo tentativo. Questa quota di mosse casuali ha un costo: chi sceglie a caso
  una mossa su dieci diventa al massimo il migliore fra i giocatori che scelgono
  a caso, che resta peggiore del migliore in assoluto.
- Si può valutare una strategia con partite giocate da un'altra, purché le si
  pesi: una partita che la strategia da valutare avrebbe giocato spesso, e
  l'altra di rado, conta molto; una che la prima non giocherebbe mai non conta
  niente. Il peso è il rapporto fra le probabilità di quelle mosse per l'una e
  per l'altra strategia, e per questo non serve sapere nulla dell'ambiente;
  serve però che l'archivio contenga tutto ciò che la strategia da valutare
  potrebbe fare.
- I pesi, però, sono fragili: bastano poche mosse perché diventino minuscoli o
  enormi. Tre mosse scelte a caso e indovinate pesano già otto volte tanto, e
  una sola mossa che la strategia da valutare non farebbe mai cancella dalla
  stima tutto il tratto di partita che la precede. Sulle partite corte il metodo
  funziona bene, su quelle lunghe diventa inaffidabile.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un metodo Monte Carlo stima il valore di uno stato come media dei ritorni
  osservati a partire da quello stato: non richiede un modello dell'ambiente, ma
  solo episodi giocati fino in fondo.
- Lo stimatore a prima visita usa un ritorno per episodio, è non distorto e il
  suo errore decresce come $1/\sqrt{n}$; quello a ogni visita usa tutti i
  ritorni ed è distorto per $n$ finito. Tutti e due convergono al valore vero.
- Non c'è bootstrapping: il bersaglio è il ritorno osservato, quindi le stime
  non si influenzano fra loro, ma hanno varianza alta e sono disponibili solo
  a episodio concluso.
- Per migliorare una policy, e non solo valutarla, si stimano i valori delle
  azioni $Q^\pi(s,a)$, da cui la policy greedy si ricava senza il modello, e
  serve esplorazione: gli inizi esplorativi (un'ipotesi teorica) oppure le
  policy $\varepsilon$-soft (la soluzione pratica), con le quali però
  l'alternanza converge alla migliore policy $\varepsilon$-soft, non alla
  migliore in assoluto.
- L’importance sampling permette di valutare una policy $\pi$ con dati generati
  da un'altra policy $b$, pesando le traiettorie con $\rho = \prod \pi(a_k\mid
  s_k)/b(a_k\mid s_k)$. Le probabilità di transizione si cancellano, quindi non
  serve il modello, ma serve la copertura.
- La variante pesata dell'importance sampling è distorta ma molto più
  stabile di quella ordinaria, e in pratica si preferisce.
```

`````
