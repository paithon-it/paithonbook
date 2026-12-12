---
titolo_ricerca: "Reinforcement learning gerarchico: le opzioni"
descrizione: "Come un agente decide a intervalli e non a ogni passo:
  comportamenti richiamabili per nome, che cosa si guadagna e si paga, e chi dà
  gli obiettivi."
---
# Decidere ogni tanto invece che sempre

Quando a un agente si cambia l'obiettivo, che cosa resta di tutto ciò che ha
imparato?

La domanda si studia su un banco di prova classico, la pianta di quattro
stanze. Le stanze sono collegate da quattro porte, che sono gli unici
passaggi fra l'una e l'altra:

```text
#############
#     #     #
#     #     #
#           #      <- porta fra le due stanze di sopra
#     #     #
#     #     #
## ####     #      <- porta fra le due stanze di sinistra
#     #### ##      <- porta fra le due stanze di destra
#     #     #
#     #     #
#           #      <- porta fra le due stanze di sotto
#     #     #
#############
```

Un agente che si muove di una casella alla volta impara senza difficoltà a
raggiungere la casella indicata come traguardo, e per farlo gli serve qualche
migliaio di passi. Se però il traguardo viene spostato in un'altra stanza,
l'agente ricomincia da capo, anche nella parte che conosceva già a memoria:
come uscire dalla stanza in cui si trova, che ha percorso mille volte e che non
è cambiata in nulla.

Il limite dipende dalla forma in cui l'agente conserva ciò che ha imparato: la
tabella dei valori del {doc}`capitolo sul reinforcement
learning </ReinforcementLearning/overview>`, con un valore per ogni coppia
(casella, azione). Ciascuno di quei valori dice quanto conviene un'azione *per
quel traguardo*: [se il traguardo cambia, ogni numero va
ricalcolato]{.pt-matita}. Vorremmo quindi conservare, invece di singole azioni,
un pezzo di comportamento come «esci da questa stanza», che serve per tutti i
traguardi che si trovano fuori da quella stanza.

## Un pezzo di comportamento che si può chiamare per nome

`````{tab} Elementare

In una partita di pallacanestro nessun giocatore decide passo per passo dove
mettere il piede: la squadra decide lo schema da giocare. Lo schema è un'azione
di gioco che in settimana la squadra ha provato cento volte, e che in campo si
esegue come un gesto solo.

Ogni schema è fatto di tre parti. La prima è il momento in cui lo si può
chiamare, che non è un momento qualsiasi: a metà campo, con la palla in mano,
lo schema ha senso, mentre dalla propria area non ne avrebbe. La seconda è ciò
che succede mentre lo schema è in corso: i passaggi e i movimenti senza
palla che ogni giocatore ha provato in settimana. La terza è il modo in cui lo
schema finisce, stabilito in anticipo: il tiro parte, oppure lo schema si
interrompe e si torna al gioco libero.

Anche una sequenza di passi imparata a memoria, ed eseguita sempre nello stesso
modo, ha un inizio, una parte centrale e una fine. [Lo schema vero, invece,
guarda il campo mentre lo si esegue]{.pt-matita}: adatta i movimenti alla
disposizione della difesa, e finisce prima o dopo a seconda di come va
l'azione. Per questo chi lo chiama può smettere di pensarci, sapendo che sarà
lo schema stesso a stabilire quando è finito.

Chi chiama lo schema decide di rado, una volta ogni dieci secondi invece che
dieci volte al secondo, e anche per lui quei dieci secondi sono un gesto solo:
ha chiamato uno schema, e lo schema riesce oppure no. I giocatori che lo
eseguono, in quei dieci secondi, non scelgono che cosa giocare: seguono lo
schema, e si adattano soltanto a ciò che vedono.

`````

`````{tab} Superiore

Il quadro delle opzioni {cite}`sutton1999options` formalizza questa struttura
come una tripla. Un'opzione $\omega = \langle I_\omega, \pi_\omega,
\beta_\omega\rangle$ è definita da

- un **insieme di avvio** (*initiation set*) $I_\omega \subseteq S$, gli
  stati da cui l'opzione può partire;
- una **sotto-policy** (*intra-option policy*) $\pi_\omega(a \mid s)$, che
  sceglie le azioni elementari finché l'opzione è in corso;
- una **condizione di terminazione** (*termination condition*)
  $\beta_\omega(s) \in [0,1]$, che dà la probabilità che l'opzione termini
  nello stato $s$.

L'agente opera quindi su due livelli: una **policy sulle opzioni** (*policy
over options*) $\pi_\Omega(\omega \mid s)$, che sceglie quale opzione avviare, e
le sotto-policy $\pi_\omega$, che eseguono l'opzione scelta. [La differenza
rispetto a una macro classica sta nel ciclo chiuso]{.pt-matita}. Una macro è
una sequenza fissa di azioni elementari, eseguita senza osservare lo stato.
Un'opzione, invece, ha una sotto-policy che osserva lo stato a ogni passo e
una condizione di terminazione che dipende dallo stato, eventualmente in modo
stocastico; di conseguenza reagisce a ciò che accade e termina quando serve.
Anche la sequenza fissa rientra nel quadro, come caso particolare. È
un'opzione *semi-markoviana*, cioè un'opzione in cui sotto-policy e
terminazione possono dipendere dalla storia dall'avvio in poi; nella sequenza
fissa ne dipendono soltanto attraverso il numero di passi trascorsi
{cite}`sutton1999options`.

Un'opzione dura $k$ passi, e $k$ è una variabile casuale: gli istanti di
decisione non sono più equispaziati, e il processo visto dal livello alto è un
**semi-MDP** (*semi-Markov decision process*). Di conseguenza cambia anche la
regola di aggiornamento, che diventa

$$
Q(s,\omega) \leftarrow Q(s,\omega) + \alpha
\Big[ r_{1} + \gamma r_{2} + \dots + \gamma^{k-1} r_{k}
      + \gamma^{k} \max_{\omega'} Q(s',\omega') - Q(s,\omega) \Big],
$$

dove $s$ è lo stato in cui l'opzione è stata avviata, $s'$ quello in cui è
terminata, $r_1,\dots,r_k$ le ricompense ricevute durante l'esecuzione
dell'opzione, $\gamma$ il fattore di sconto e $\alpha$ il tasso di
apprendimento. Rispetto al Q-learning a un passo cambiano due cose: al posto
della ricompensa singola compare la somma scontata delle ricompense raccolte
durante l'opzione, e lo sconto sul valore dello stato d'arrivo si applica $k$
volte invece di una, perché fra le due decisioni sono trascorsi $k$ passi e
non $1$.

Il quadro lascia aperti i problemi su cui lavora la ricerca: identificare i
sotto-obiettivi, apprendere la policy sulle opzioni e apprendere le
sotto-policy. Per trovare i sotto-obiettivi si seguono di solito strade
diverse. Una consiste nel cercare gli stati collo di bottiglia,
attraverso i quali passano molte delle traiettorie che arrivano a destinazione;
le porte di una pianta a stanze ne sono l'esempio da manuale
{cite}`mcgovern2001automatic`. Un'altra fa imparare all'agente abilità senza
ricompensa, massimizzando l'informazione mutua fra l'abilità scelta e gli stati
che essa visita {cite}`eysenbach2019diversity`. Infine si può rinunciare a
sotto-obiettivi espliciti e apprendere le opzioni insieme alla policy che le
sceglie, come fa l'option-critic {cite}`bacon2017optioncritic`.

`````

Il pezzo di comportamento che si può chiamare per nome è detto **opzione** (in
inglese *option*, il nome corrente sia nella letteratura sia nel codice).

## Quello che si guadagna, e quello che si paga

`````{tab} Elementare

Uno schema, una volta provato, serve in ogni partita, e in questo sta il primo
guadagno: quando cambia l'avversario la squadra non deve imparare di nuovo a
uscire dal pressing, ma soltanto quando chiamare lo schema. Per questo una
squadra nuova può cominciare a giocare in una settimana: i giocatori che hanno
imparato gli schemi altrove li portano già pronti.

Il secondo guadagno si vede in una squadra alle prime armi. Se prova un gesto
alla volta, scelto a caso, la squadra resta a girare nella propria metà campo,
perché per arrivare sotto il canestro avversario servono molti gesti giusti uno
dopo l'altro, e scegliendoli a caso quella sequenza non si ottiene quasi mai.
Uno schema intero, anche scelto alla cieca, porta invece la squadra nella metà
campo avversaria al primo tentativo, e solo lì scopre che cosa le serve
imparare.

I costi, però, sono tre, e nessuno è trascurabile. Il primo è inventare gli
schemi, che non nascono da soli: chi li prepara deve sapere già in quale punto
il gioco si blocca e quali movimenti lo sbloccano.

Il secondo costo è scegliere quali schemi tenere nel repertorio, un problema
diverso dal primo. Provarli tutti è impossibile: con quattro gesti possibili,
le sequenze lunghe dieci gesti sono più di un milione, mentre in una settimana
se ne provano una dozzina. Qualunque repertorio è quindi una scommessa su quali
dodici schemi scegliere.

Il terzo costo è quello che si tende a dimenticare, e riguarda la qualità del
gioco. Uno schema porta dove è stato preparato per portare, e richiede il suo
tempo. Una squadra che gioca soltanto a schemi non sa approfittare del pallone
perso dall'avversario con il canestro libero davanti: chiama il suo schema, lo
esegue con cura, e arriva dall'altra parte tre secondi più tardi, quando
giocando libera le sarebbero bastati due passi. [Con i soli schemi si perdono
le scorciatoie]{.pt-matita}.

Da quest'ultimo costo nasce la scelta abituale: gli schemi si aggiungono al
gioco libero, senza sostituirlo. Una squadra che dispone di entrambi chiama lo
schema quando il campo è chiuso e gioca liberamente quando la strada è aperta.
Così evita quel costo, ma non del tutto: se lo schema funziona abbastanza bene,
la squadra si abitua a chiamarlo, e non prova più la scorciatoia che avrebbe
trovato da sola.

`````

`````{tab} Superiore

Il vantaggio principale è l'efficienza nei campioni: una sotto-policy
appresa una volta si riusa per traguardi e compiti diversi, e la gerarchia è
quindi anzitutto una forma di *transfer learning*. Il secondo vantaggio
riguarda l'esplorazione. Avviando opzioni, l'agente copre distanze che una
passeggiata casuale di azioni elementari non copre quasi mai; per questo la
gerarchia si adotta di solito quando le ricompense sono rade.

I costi sono di tre tipi, e l'ultimo è quello che si tende a dimenticare.

- La conoscenza del dominio. Il quadro originale presuppone che i
  sotto-obiettivi siano dati. Quando non lo sono, trovarli è il problema da
  risolvere, e non un semplice preliminare.
- La complessità combinatoria. Il numero delle macro possibili cresce in modo
  esponenziale con la loro lunghezza: non si possono quindi enumerare tutte, e
  la policy di alto livello va approssimata come tutto il resto.
- La qualità. [Una policy che contiene macro può essere peggiore di una
  composta di sole azioni elementari]{.pt-matita}, perché una macro scavalca
  percorsi più corti che le azioni singole avrebbero trovato. La causa non sta
  nell'algoritmo, ma nel fatto che l'insieme delle traiettorie percorribili si
  restringe. Da qui la scelta progettuale standard: le opzioni si
  aggiungono all'insieme delle azioni elementari invece di sostituirlo, e in
  questo modo l'ottimo raggiungibile resta quello di prima. Raggiungibile,
  però, non vuol dire raggiunto: le opzioni cambiano gli stati che l'agente
  visita, e un'opzione sufficientemente efficace sottrae all'apprendimento
  proprio le visite che servirebbero a scoprire la strada migliore. L'agente
  impara quindi più in fretta all'inizio, ma raggiunge l'ottimo più tardi,
  oppure non lo raggiunge affatto; se nel complesso il vantaggio prevalga
  dipende da quanto le opzioni sono adatte al compito.

Già il lavoro che ha fondato il quadro avverte che troppe opzioni possono
rallentare anche la pianificazione, come accade con i macro-operatori usati
senza misura (l’*utility problem*) {cite}`sutton1999options`. Jong, Hester e
Stone osservano inoltre che aggiungere opzioni alle azioni elementari aiuta
solo in contesti limitati, e può peggiorare l'apprendimento perché distorce
l'esplorazione {cite}`jong2008utility`. Quanto al guadagno, il risparmio di
campioni deriva in buona parte dall'apprendimento *intra-option*: ogni azione
eseguita aggiorna il valore di tutte le opzioni che in quello stato l'avrebbero
scelta, e non solo di quella in corso {cite}`sutton1999options`.

`````

### In pratica: quattro stanze, con e senza opzioni

Lo stesso banco di prova, la pianta a quattro stanze, mostra il risparmio di
esperienza, le scorciatoie perse e la ragione per cui le opzioni si aggiungono
alle mosse invece di sostituirle. Le opzioni sono otto,
due per ogni porta: una per ciascuna delle due stanze che la porta collega.
Ogni opzione conduce alla propria porta per la via più breve all'interno della
stanza, e lì termina.

Sullo stesso problema si addestrano poi tre agenti: il primo dispone soltanto
delle quattro mosse, il secondo delle mosse e delle opzioni, il terzo soltanto
delle opzioni. Ogni passo elementare dà una ricompensa di $-1$. Poiché
l'agente massimizza il ritorno, il segno negativo lo spinge a cercare la strada
più corta, e i valori appresi si leggono come il numero di passi che mancano al
traguardo, cambiato di segno.

Ogni episodio parte da una casella estratta a caso e termina quando l'agente
raggiunge il traguardo. Tutti e tre gli agenti esplorano a caso nel $10\%$ dei
casi, aggiornano le stime con un tasso di apprendimento di $0{,}25$ e non
scontano il futuro, perché il compito termina sempre. Partono inoltre
pessimisti: ogni azione ha inizialmente un valore di $-60$, molto al di sotto
dei valori veri.

```python
import numpy as np
from collections import deque

MAPPA = ["#############", "#     #     #", "#     #     #", "#           #",
         "#     #     #", "#     #     #", "## ####     #", "#     #### ##",
         "#     #     #", "#     #     #", "#           #", "#     #     #",
         "#############"]
MOSSE = [(-1, 0), (1, 0), (0, -1), (0, 1)]
libera = lambda s: MAPPA[s[0]][s[1]] == " "
CELLE = [(r, c) for r in range(13) for c in range(13) if libera((r, c))]
vicini = lambda s: [(s[0]+dr, s[1]+dc) for dr, dc in MOSSE
                    if libera((s[0]+dr, s[1]+dc))]

# Una porta e' una cella libera con due soli vicini, e opposti fra loro.
PORTE = [s for s in CELLE if len(vicini(s)) == 2
         and vicini(s)[0][0] + vicini(s)[1][0] == 2 * s[0]
         and vicini(s)[0][1] + vicini(s)[1][1] == 2 * s[1]]
assert len(PORTE) == 4, PORTE

# Le stanze sono le componenti connesse che restano togliendo le porte.
STANZA, resto = {}, [s for s in CELLE if s not in PORTE]
for s in resto:
    if s in STANZA:
        continue
    coda, etichetta = deque([s]), len(set(STANZA.values()))
    STANZA[s] = etichetta
    while coda:
        x = coda.popleft()
        for v in vicini(x):
            if v not in STANZA and v not in PORTE:
                STANZA[v] = etichetta
                coda.append(v)
assert len(set(STANZA.values())) == 4

def politica_verso(porta, st):
    """La sotto-politica di un'opzione: il cammino piu' breve fino a `porta`
    restando dentro la stanza `st`. L'insieme di avvio e' la stanza piu' le
    porte che vi si aprono; la terminazione e' l'arrivo."""
    dentro = {s for s in resto if STANZA[s] == st}
    dentro |= {p for p in PORTE if any(STANZA.get(v) == st for v in vicini(p))}
    dist, coda = {porta: 0}, deque([porta])
    while coda:
        x = coda.popleft()
        for v in vicini(x):
            if v in dentro and v not in dist:
                dist[v] = dist[x] + 1
                coda.append(v)
    return {s: min((a for a in range(4)
                    if (s[0]+MOSSE[a][0], s[1]+MOSSE[a][1]) in dist),
                   key=lambda a: dist[(s[0]+MOSSE[a][0], s[1]+MOSSE[a][1])])
            for s in dist if s != porta}

OPZIONI = [(p, politica_verso(p, st)) for p in PORTE
           for st in sorted({STANZA[v] for v in vicini(p)})]
IDX = {s: i for i, s in enumerate(CELLE)}
N, NA = len(CELLE), 4 + len(OPZIONI)
print(f"{N} caselle libere, {len(PORTE)} porte, {len(OPZIONI)} opzioni")

def tabelle(meta):
    """Dove si finisce e in quanti passi, per ogni stato e ogni azione.
    L'ambiente e' deterministico, quindi si calcola una volta sola."""
    dove = np.zeros((N, NA), int)
    passi = np.zeros((N, NA), int)
    valida = np.zeros((N, NA), bool)
    for s, i in IDX.items():
        for a in range(4):
            v = (s[0] + MOSSE[a][0], s[1] + MOSSE[a][1])
            dove[i, a] = IDX[v if libera(v) else s]
            passi[i, a], valida[i, a] = 1, True
        for j, (porta, pol) in enumerate(OPZIONI):
            if s not in pol:
                continue
            x, k = s, 0
            while x != porta and x != meta:        # si ferma anche sul traguardo
                m = MOSSE[pol[x]]
                x = (x[0] + m[0], x[1] + m[1])
                k += 1
            dove[i, 4+j], passi[i, 4+j], valida[i, 4+j] = IDX[x], k, True
    return dove, passi, valida

def allena(meta, usa, episodi=300, semi=5, tetto=300):
    """`usa` e' la maschera che dice quali azioni l'agente ha a disposizione."""
    dove, passi, valida = tabelle(meta)
    ammesse, fine = valida & usa, IDX[meta]
    costo_iniziale, costo_finale = [], []
    for seme in range(semi):
        rng = np.random.default_rng(seme)
        Q = np.where(ammesse, -60.0, -np.inf)    # partenza molto pessimista
        storia = []
        for _ in range(episodi):
            s, tot = int(rng.integers(N)), 0
            while s != fine and tot < tetto:
                lista = np.flatnonzero(ammesse[s])
                a = (rng.choice(lista) if rng.random() < 0.1
                     else int(lista[np.argmax(Q[s, lista])]))
                s2, k = int(dove[s, a]), int(passi[s, a])
                tot += k
                futuro = 0.0 if s2 == fine else Q[s2, ammesse[s2]].max()
                # l'aggiornamento semi-MDP: -k perche' ogni passo costa 1;
                # gamma = 1, perche' il compito finisce sempre
                Q[s, a] += 0.25 * (-k + futuro - Q[s, a])
                s = s2
            storia.append(tot)
        costo_iniziale.append(np.mean(storia[:50]))
        lunghezze = []                       # la politica imparata, senza esplorare
        for s0 in range(N):
            s, tot = s0, 0
            while s != fine and tot < tetto:
                a = int(np.argmax(np.where(ammesse[s], Q[s], -np.inf)))
                tot += int(passi[s, a])
                s = int(dove[s, a])
            lunghezze.append(tot)
        costo_finale.append(np.mean(lunghezze))
    return np.mean(costo_iniziale), np.mean(costo_finale)

def ottimo(meta):
    """Il minimo possibile: cammino piu' breve da ogni cella, a mosse singole."""
    dist, coda = {meta: 0}, deque([meta])
    while coda:
        x = coda.popleft()
        for v in vicini(x):
            if v not in dist:
                dist[v] = dist[x] + 1
                coda.append(v)
    assert len(dist) == N, (len(dist), N)
    return np.mean([dist[s] for s in CELLE])

M_MOSSE = np.zeros((N, NA), bool); M_MOSSE[:, :4] = True
M_OPZ = np.zeros((N, NA), bool);   M_OPZ[:, 4:] = True

for nome, meta in (("una porta", PORTE[3]), ("un angolo di stanza", (11, 11))):
    print(f"\ntraguardo: {nome} {meta}   "
          f"(il minimo possibile e' {ottimo(meta):.1f} passi)")
    for etichetta, usa in (("solo le quattro mosse", M_MOSSE),
                           ("mosse piu' opzioni", M_MOSSE | M_OPZ),
                           ("solo le opzioni", M_OPZ)):
        iniziale, finale = allena(meta, usa)
        print(f"   {etichetta:22s}  primi 50 episodi: {iniziale:6.1f} passi"
              f"   politica finale: {finale:6.1f}")
```

```text
104 caselle libere, 4 porte, 8 opzioni

traguardo: una porta (10, 6)   (il minimo possibile e' 8.5 passi)
   solo le quattro mosse   primi 50 episodi:   85.1 passi   politica finale:   20.1
   mosse piu' opzioni      primi 50 episodi:   21.6 passi   politica finale:   17.3
   solo le opzioni         primi 50 episodi:   15.7 passi   politica finale:   14.7

traguardo: un angolo di stanza (11, 11)   (il minimo possibile e' 10.4 passi)
   solo le quattro mosse   primi 50 episodi:  108.6 passi   politica finale:   25.3
   mosse piu' opzioni      primi 50 episodi:   94.5 passi   politica finale:   17.2
   solo le opzioni         primi 50 episodi:  303.6 passi   politica finale:  300.5
```

La policy finale e il minimo possibile sono medie sulle centoquattro caselle
di partenza, e la policy finale è mediata anche sui cinque semi. I valori dei
primi cinquanta episodi sono invece medie su partenze estratte a caso,
cinquanta per ciascun seme, e comprendono anche i passi spesi a esplorare. Il
minimo di $8{,}5$, per il traguardo sulla porta, è il numero medio di passi
che servono a un agente perfetto partendo da una casella qualsiasi.

Nella prima tabella il traguardo è una porta, cioè un punto che le opzioni
sanno raggiungere, e il guadagno si vede subito. Nei primi cinquanta episodi
l'agente che ha soltanto le mosse impiega in media $85{,}1$ passi per
arrivare, mentre quello che dispone anche delle opzioni ne impiega $21{,}6$,
cioè un quarto. È il risparmio di esperienza, e nasce dal fatto che una sola
decisione copre un'intera stanza.

Nell'ultima riga della stessa tabella, l'agente che ha soltanto le opzioni
impara ancora più in fretta ($15{,}7$ passi), ma poi
si ferma su una policy da $14{,}7$ passi, contro gli $8{,}5$ possibili. Quel
$14{,}7$ non è però il limite del suo repertorio. In questo caso il traguardo
è una porta, l'opzione in corso si ferma appena la raggiunge, e quindi anche
con le sole opzioni la strada da $8{,}5$ passi esiste. È l'apprendimento a non
trovarla, e in trecento episodi non la trova nessuno dei tre agenti: le opzioni
accelerano l'apprendimento, ma non accorciano il cammino.

La seconda tabella mostra invece il limite di questo repertorio. Il traguardo
si trova in un angolo di una stanza, dove nessuna opzione conduce, e l'agente
che ha soltanto le opzioni non lo raggiunge mai. I suoi $300{,}5$ passi
corrispondono al tetto fissato nella simulazione per non girare all'infinito;
sono poco più di trecento perché il tetto ferma l'agente alla fine
dell'opzione in corso, e non a metà. L'agente che combina mosse e opzioni
raggiunge invece il traguardo, e ottiene la policy migliore fra le tre
($17{,}2$ passi dopo trecento episodi): le opzioni gli sono servite a
propagare i valori da una stanza all'altra, le mosse a percorrere l'ultimo
tratto.

Trecento episodi, però, descrivono soltanto la fase iniziale. Se si prolunga
l'addestramento, i due agenti che dispongono delle mosse si scambiano di posto:

```python
for nome, meta in (("una porta", PORTE[3]), ("un angolo", (11, 11))):
    for etichetta, usa in (("solo le quattro mosse", M_MOSSE),
                           ("mosse piu' opzioni", M_MOSSE | M_OPZ)):
        _, finale = allena(meta, usa, episodi=1000)
        print(f"{nome:10s} {etichetta:22s} dopo mille episodi: {finale:5.1f}")
```

```text
una porta  solo le quattro mosse  dopo mille episodi:   8.6
una porta  mosse piu' opzioni     dopo mille episodi:  14.0
un angolo  solo le quattro mosse  dopo mille episodi:  10.6
un angolo  mosse piu' opzioni     dopo mille episodi:  13.3
```

L'agente che ha soltanto le mosse arriva a meno di mezzo passo dal minimo,
mentre quello che ha anche le opzioni resta cinque passi e mezzo sopra il
minimo sulla porta, e quasi tre sull'angolo. Le opzioni che all'inizio lo
hanno fatto partire più in fretta adesso lo trattengono. La spiegazione più
plausibile è il costo che si tende a dimenticare: le opzioni sono abbastanza
efficaci, l'agente le chiama, e così non compie le visite che gli avrebbero
rivelato la strada più corta. L'esperimento, però, misura il ritardo e non la
sua causa. [Aggiungere le opzioni lascia raggiungibile la strada migliore, ma
non garantisce che la si trovi]{.pt-matita}.

## Dove i sotto-obiettivi non li dà nessuno

Nel banco di prova delle quattro stanze è bastata una regola di poche righe per
trovare i sotto-obiettivi, cioè le porte: sono le caselle che hanno due soli
vicini, uno di fronte all'altro. Questa facilità è un privilegio della pianta
a stanze, perché in un problema reale nessuno fornisce già pronto il
repertorio delle opzioni. Le architetture che si incaricano di costruirlo si
dividono in due famiglie, a seconda di chi decide che cosa.

La prima famiglia non stabilisce niente in anticipo, e fa imparare le opzioni
insieme alla policy che le sceglie. L’**option-critic**
{cite}`bacon2017optioncritic` applica alle opzioni il metodo del
{doc}`gradiente di policy </DeepReinforcementLearning/policy-gradient>` per
regolare che cosa fa ciascuna opzione e quando termina. Quale opzione conviene
avviare si impara nello stesso tempo, con un metodo che l'architettura lascia
libero: negli esperimenti degli autori è una variante del Q-learning. Nessuno
deve scrivere un sotto-obiettivo: basta indicare quante opzioni si vogliono. Il
gradiente della terminazione prolunga un'opzione negli stati in cui continuarla
vale più della media delle alternative, e la interrompe dove vale meno. In
formule, il gradiente del valore rispetto ai parametri $\vartheta$ della
condizione di terminazione è una somma pesata, sugli stati e sulle opzioni
incontrati, del termine

$$
-\,\frac{\partial\beta_{\omega,\vartheta}(s')}{\partial\vartheta}\,
\big(Q_\Omega(s',\omega) - V_\Omega(s')\big),
$$

dove $Q_\Omega(s,\omega)$ è il valore di proseguire con l'opzione $\omega$
dallo stato $s$, e
$V_\Omega(s)=\sum_{\omega}\pi_\Omega(\omega\mid s)\,Q_\Omega(s,\omega)$ è la
sua media sulle opzioni, ciascuna pesata con la probabilità che la policy di
alto livello la scelga in quello stato. Senza vincoli, però, le terminazioni
degenerano: le opzioni durano un passo solo, oppure un'opzione sola finisce per
fare tutto. Per questo in pratica si aggiunge un piccolo costo a ogni cambio di
opzione {cite}`harb2018waiting`.

La seconda famiglia divide i compiti: il livello alto indica un obiettivo, e il
livello basso lo raggiunge nel modo che ritiene migliore. L'immagine è quella
di un feudo, in cui il signore assegna il territorio senza occuparsi di come
viene lavorato. Da qui prendono il nome le **FeUdal Networks**
{cite}`vezhnevets2017feudal`, ispirate al lavoro di Dayan e Hinton. Un modulo
*manager* opera a una scala temporale lenta e fissa gli obiettivi; un modulo
*worker* li traduce in azioni elementari a ogni passo dell'ambiente.
L'obiettivo è una direzione in uno spazio latente appreso, e il worker riceve
una ricompensa intrinseca, generata dall'agente stesso, che misura quanto il
suo spostamento nello spazio latente è allineato con quella direzione.

[Le due famiglie servono soprattutto dove la ricompensa arriva di
rado]{.pt-matita}: una decisione di alto livello copre in una sola volta un
tratto che, a passi elementari, si percorrerebbe soltanto con molta fortuna.
Nella seconda famiglia, però, il problema si ripresenta un livello più in
basso. Il livello basso, per imparare a raggiungere un obiettivo, ha bisogno di
sapere quando lo ha raggiunto, mentre il punteggio del gioco può arrivare
migliaia di passi dopo, quando la porta attraversata è ormai lontana nel tempo.

L’**h-DQN** {cite}`kulkarni2016hdqn` affronta proprio questo punto. Un livello
alto sceglie un obiettivo (in un gioco, «arriva alla scala», «prendi la
chiave»), un livello basso sceglie le azioni per raggiungerlo, e quando
l'obiettivo è raggiunto l'agente stesso assegna al livello basso una
ricompensa intrinseca. Questa ricompensa non entra nel punteggio del gioco:
serve soltanto a comunicare al livello basso che ci è arrivato.

L'h-DQN, però, non trova gli obiettivi da sé. Su *Montezuma's Revenge* li
ricava da un rivelatore di oggetti scritto a mano (la scala, la chiave, la
porta), e riceve quindi dall'esterno proprio ciò che si sarebbe voluto
apprendere. Il metodo mostra che due livelli e una ricompensa intrinseca
superano il problema delle ricompense rade quando gli obiettivi sono dati;
trovarli resta il compito dei metodi che li apprendono, come l’option-critic e
le FeUdal Networks.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un’opzione è un pezzo di comportamento che si chiama per nome, come uno
  schema in una partita: si sa da dove lo si può avviare, che cosa succede
  mentre è in corso e quando è finito. A differenza di una sequenza di passi
  imparata a memoria, lo schema guarda il campo mentre lo si esegue: si adatta
  alla disposizione della difesa, e finisce quando serve.
- Chi chiama lo schema decide di rado, e decide soltanto quale schema
  usare; chi lo esegue non sceglie che cosa giocare. I guadagni sono due: un
  pezzo di comportamento imparato una volta si riusa per obiettivi diversi,
  invece di essere imparato di nuovo a ogni cambio di traguardo; e uno schema
  intero, anche scelto alla cieca, porta la squadra lontano, dove i gesti
  scelti a caso non arriverebbero quasi mai.
- I costi sono tre: qualcuno deve inventare gli schemi; provarli tutti è
  impossibile; e chi gioca soltanto a schemi perde le scorciatoie, perché lo
  schema porta dove è stato preparato per portare anche quando sarebbero
  bastati due passi.
- Per questo gli schemi si aggiungono al gioco libero, senza sostituirlo: chi
  dispone di entrambi chiama lo schema quando serve e gioca liberamente quando
  la strada è aperta. Nelle quattro stanze chi ha soltanto gli schemi impara
  prima di tutti, ma se il traguardo è in un punto dove nessuno schema conduce
  non lo raggiunge mai. Chi ha schemi e mosse parte più in fretta, ma alla
  lunga resta qualche passo sopra chi ha soltanto le mosse, probabilmente
  perché gli schemi che funzionano abbastanza bene gli tolgono la voglia di
  cercare la scorciatoia.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un’opzione {cite}`sutton1999options` è la tripla
  $\omega = \langle I_\omega, \pi_\omega, \beta_\omega\rangle$, formata da
  insieme di avvio, sotto-policy e condizione di terminazione. È a ciclo
  chiuso, perché sotto-policy e terminazione osservano lo stato; la macro
  classica, sequenza fissa di azioni, ne è la versione cieca:
  un'opzione semi-markoviana che dipende soltanto dai passi trascorsi.
  L'agente opera su due livelli, la policy sulle opzioni
  $\pi_\Omega(\omega \mid s)$ e le sotto-policy $\pi_\omega(a \mid s)$.
- Un'opzione dura $k$ passi, con $k$ casuale, quindi il processo visto dal
  livello alto è un semi-MDP: nell'aggiornamento compare $\gamma^{k}$ al posto
  di $\gamma$, e le ricompense raccolte durante l'opzione si accumulano e si
  scontano.
- I guadagni sono l’efficienza nei campioni, perché una sotto-policy appresa
  una volta si riusa e si trasferisce, e l’esplorazione, perché avviando
  opzioni si coprono distanze che una passeggiata casuale di azioni elementari
  non copre quasi mai.
- Il costo che si tende a dimenticare è la qualità: una policy che sceglie
  solo fra opzioni può essere peggiore di una composta di sole azioni
  elementari, perché scavalca percorsi più corti. Per questo le opzioni si
  aggiungono all'insieme delle azioni invece di sostituirlo, e l'ottimo
  raggiungibile resta inalterato. Raggiungibile, però, non significa
  raggiunto: un'opzione sufficientemente efficace sottrae all'apprendimento le
  visite necessarie a scoprire la traiettoria ottima. È la spiegazione più
  plausibile del ritardo misurato nelle quattro stanze (a mille episodi, 14,0
  passi contro 8,6).
- Trovare i sotto-obiettivi è il problema aperto. L’option-critic
  {cite}`bacon2017optioncritic` apprende sotto-policy e terminazioni con un
  teorema del gradiente di policy per le opzioni, e chiede soltanto *quante*
  opzioni usare; le FeUdal Networks {cite}`vezhnevets2017feudal` separano un
  manager lento, che fissa gli obiettivi, da un worker che li esegue; l’h-DQN
  {cite}`kulkarni2016hdqn` innesta i due livelli su una ricompensa intrinseca,
  ma riceve gli obiettivi dall'esterno.
```
`````

La gerarchia cambia l'unità di misura del tempo: il livello alto vede un
episodio fatto di poche decisioni, e il livello basso stabilisce quanto dura
ciascuna. Resta aperto il punto su cui l'h-DQN si appoggia: la ricompensa
intrinseca che l'agente si dà quando raggiunge l'obiettivo assegnato.
Nelle quattro stanze non serviva, perché la ricompensa di $-1$ a ogni passo
fornisce un segnale continuo; serve invece dove la ricompensa dell'ambiente è
rada. Le ricompense intrinseche legate alla novità e alla sorpresa sono il
cuore della {doc}`sezione sull'esplorazione <esplorazione-e-ricompensa>`.
