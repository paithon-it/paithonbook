---
titolo_ricerca: "Algoritmi di ricerca: a tentoni e con l'euristica"
descrizione: "Come si cerca un percorso senza avversari: due modi di procedere a
  tentoni, un rompicapo da contare e la stima di quanto manca che orienta la
  ricerca."
---
# Cercare senza avversari: a tentoni e con l’euristica

Se chiedi al telefono la strada per una città a trecento chilometri, la
risposta arriva in un istante. Eppure fra il punto di partenza e quello di
arrivo ci sono milioni di incroci, e le strade che li collegano sono ancora di
più: se il telefono le provasse tutte, non avrebbe finito nemmeno a sera.

In realtà il telefono non le prova tutte: guarda quasi soltanto nella
direzione giusta, e una parte del lavoro l’ha già svolta prima della tua
domanda, calcolando una volta per tutte i costi di certi percorsi. La parte
di questo lavoro che è ricerca vera e propria si capisce meglio in un problema
senza avversari, perché l’avversario, che compare con i {doc}`giochi
</Ricerca/giocare-contro-qualcuno>`, cambia le regole della ricerca.

## Cercare a tentoni: due modi, e i loro difetti

Prima di dare una direzione alla ricerca, vediamo come si comporta senza.
Quando non si sa niente di dove stia la meta, i modi di esplorare un albero
sono due: la **ricerca in ampiezza** (*breadth-first search*) e la **ricerca
in profondità** (*depth-first search*). Si distinguono soltanto per l’ordine in
cui aprono i nodi. Aprire un nodo, o *espanderlo*, significa esaminare le mosse
ammesse nel suo stato e generare i nodi a cui portano.

`````{tab} Elementare

Sei in un labirinto e cerchi l’uscita. Puoi seguire due strategie, opposte fra
loro.

Con la prima, in ampiezza, allaghi il labirinto: è come se l’acqua entrasse dal
punto in cui ti trovi e avanzasse di un metro alla volta in tutti i corridoi
insieme. In pratica fai un passo in ogni corridoio, poi torni indietro e fai il
secondo passo in ogni corridoio, poi il terzo.

Il vantaggio è enorme: quando l’acqua tocca l’uscita, sei sicuro che quella sia
la strada più corta, perché per nessun’altra via l’acqua avrebbe potuto
arrivarci prima. Lo svantaggio è altrettanto grande: per allagare devi
ricordare tutti i punti già bagnati, e sono tantissimi.

Con la seconda strategia, in profondità, scegli un corridoio e lo segui fino in
fondo; se finisce contro un muro, torni all’ultimo bivio e prendi l’altra
strada. È come srotolare un filo dietro di te: non devi ricordare tutti i punti
in cui sei stato, ma soltanto il filo che hai alle spalle. Il filo è lungo
quanto la profondità a cui sei sceso, ed è poca cosa rispetto ai punti bagnati
che con l’acqua dovevi ricordare.

Lo svantaggio è che la strada che trovi può essere assurdamente lunga, senza
alcun limite, perché ti fermi alla prima uscita che incontri e non alla più
vicina: se il primo corridoio gira per mezzo edificio prima di sbucare
all’esterno, la tua strada è quella. Se poi un corridoio prosegue senza mai
finire né chiudersi, tu lo segui; e poiché non hai nessun motivo per tornare
indietro, non torni mai, mentre il filo che srotoli dietro di te continua ad
allungarsi.

La stessa cosa ti succede se il corridoio gira in tondo e ti riporta a un
bivio in cui eri già passato: il filo non te lo segnala, e tu continui a
girare in tondo per sempre. Contro i giri in tondo basta un gesso: segni ogni
bivio in cui metti piede, e appena ritrovi un segno torni indietro. In un
labirinto che non è infinito, adesso trovi l’uscita, se c’è; però devi
ricordare tutti i segni, e perdi il risparmio di memoria che il filo ti dava.

Le due strategie si possono anche combinare. Procedi con il filo, ma ti dai un
limite: al primo giro superi un bivio soltanto, e se l’uscita non compare
torni all’inizio e rifai tutto con un limite di due bivi, poi di tre. Rifare
ogni volta i primi corridoi sembra uno spreco, ma non lo è, perché i bivi
vicini all’inizio sono pochissimi rispetto a quelli lontani.

Ad esempio, se da ogni bivio partono dieci corridoi, ogni giro è dieci volte
più lungo del precedente: se l’ultimo giro richiede mille passi, i giri
precedenti ne hanno richiesti cento, dieci e uno, centoundici in tutto, cioè
circa un nono di mille. Rifarli aggiunge quindi circa l’undici per cento di
lavoro. In cambio conservi la poca memoria del filo e la garanzia dell’acqua:
l’uscita che trovi è la più vicina, perché il giro precedente, con un bivio in
meno, non aveva trovato nessuna uscita.

[Nessuna delle due strategie sa dove sia l’uscita, e questo è un difetto più
grave del consumo di memoria]{.pt-matita}: entrambe cercano dappertutto con lo
stesso impegno, anche nella direzione opposta a quella giusta.

`````

`````{tab} Superiore

Le due strategie differiscono per la disciplina con cui gestiscono la
**frontiera** (*frontier*), cioè l’insieme dei nodi generati e non ancora
espansi. Nella ricerca in ampiezza la frontiera è una coda (il primo nodo
entrato è il primo a uscire), in quella in profondità è una pila (l’ultimo
entrato è il primo a uscire), e da questa sola scelta discendono tutte le
proprietà.

| | ampiezza | profondità |
|---|---|---|
| trova sempre una soluzione? | sì (se esiste, e $b$ è finito) | no (rami infiniti, cicli) |
| è la più corta? | sì, a costi uniformi | no |
| tempo | $O(b^d)$ | $O(b^m)$ |
| memoria | $O(b^d)$ | $O(bm)$ |

dove $b$ è il fattore di ramificazione, $d$ la profondità della soluzione più
vicina e $m$ la profondità massima dell’albero. La tabella vale per la ricerca
**ad albero** (*tree search*), che non conserva memoria degli stati già
visitati. Se questa memoria si conserva, come farà il programma del rompicapo
delle otto tessere, la ricerca in profondità diventa completa sugli spazi
finiti, perché riconosce i cicli, ma richiede la stessa memoria che prima
risparmiava.

Fra tempo e memoria, [il vincolo che si incontra per primo è la
memoria]{.pt-matita}: la ricerca in ampiezza conserva un intero livello
dell’albero, e il numero di nodi di un livello cresce come $b^d$.

Le due ricerche si combinano nell’**approfondimento iterativo** (*iterative
deepening*): si esegue una ricerca in profondità con un limite di un passo, poi
di due, poi di tre, finché non si trova la soluzione. Il procedimento sembra
uno spreco, perché i livelli più vicini alla radice vengono rigenerati a ogni
iterazione, ma il lavoro aggiuntivo è limitato. I nodi a profondità $j$ si
generano una volta per ogni limite compreso fra $j$ e $d$, cioè $d - j + 1$
volte, e i nodi generati sono quindi in tutto

$$
N_{\text{iter}} = \sum_{j=1}^{d} (d - j + 1)\, b^{j}
\qquad \text{contro} \qquad
N = \sum_{j=1}^{d} b^{j}
$$

di una visita sola fino a $d$. Il rapporto $N_{\text{iter}}/N$ cresce con $d$ e
tende a $b/(b-1)$, senza mai raggiungerlo. Con $b = 10$, ad esempio, il lavoro
aggiuntivo è al più l’undici per cento. In cambio si conservano la memoria
$O(bd)$ della ricerca in profondità e le garanzie di quella in ampiezza, cioè
la completezza quando $b$ è finito e l’ottimalità quando i passi hanno tutti lo
stesso costo.

Korf ha mostrato che, fra le ricerche ad albero su alberi che crescono in modo
esponenziale, l’approfondimento iterativo è asintoticamente ottimo in tempo, in
memoria e nel costo del cammino trovato {cite}`korf1985depth`. Già nel 1977 il
programma di scacchi CHESS 4.5 lo usava per gestire il tempo a disposizione
sull’orologio {cite}`russell2020artificial`. È la scelta di riferimento quando
lo spazio degli stati non entra in memoria e non si sa quanto sia lontana la
soluzione.

`````

Per misurare il costo della ricerca a tentoni serve un problema abbastanza
piccolo da poter essere esplorato per intero.

## Un rompicapo con cui contare

Il rompicapo delle otto tessere è una cornice di tre caselle per lato che
contiene otto tessere numerate e una casella vuota, il buco. Una mossa consiste
nel far scivolare nel buco una delle tessere adiacenti.

I modi di disporre nove oggetti (le tessere e il buco) in nove caselle sono
$9! = 362\,880$. Il punto esclamativo si legge «fattoriale» e indica il
prodotto $9 \times 8 \times 7 \times \ldots \times 1$: ci sono nove scelte per
la prima casella, otto per la seconda, e così via. Facendo scorrere le tessere,
però, se ne raggiunge soltanto la metà, 181.440, e chi toglie dalla cornice due
tessere e le rimette scambiate di posto ha in mano un rompicapo che non si può
più risolvere.

Il motivo è un invariante, cioè una proprietà che nessuna mossa cambia.
Qualunque disposizione si può rimettere in ordine con una serie di scambi fra
due oggetti alla volta, tessere o buco, che si chiamano *trasposizioni*. Il
numero di scambi necessari dipende da come si procede, ma per una stessa
disposizione è sempre pari oppure sempre dispari: questa proprietà è la
*parità* della disposizione.

Coloriamo ora le caselle della cornice come quelle di una scacchiera. Ogni
mossa produce due effetti insieme: scambia il buco con una tessera, e quindi
inverte la parità; porta il buco su una casella dell’altro colore, e quindi
inverte il colore. Nella disposizione ordinata gli scambi necessari sono zero,
un numero pari, e il buco sta in un angolo, su una casella che chiamiamo
bianca. Da lì in poi una disposizione pari ha sempre il buco su una casella
bianca, e una disposizione dispari su una casella nera.

Scambiare a mano due tessere, invece, inverte la parità senza spostare il
buco: la corrispondenza fra parità e colore si rompe, e nessuna mossa può
ristabilirla. Le disposizioni in cui la corrispondenza è rotta sono la metà del
totale, perché, fissata la posizione del buco, le disposizioni pari sono tante
quante le dispari. L’invariante, però, non garantisce che tutte le altre
disposizioni si possano raggiungere: per saperlo serve una visita completa a
partire dalla disposizione ordinata.

Il programma del rompicapo esegue prima questa visita, in ampiezza, e conta le
posizioni che incontra. Poi cerca la soluzione aprendo gli stati uno alla
volta, e sceglie ogni volta il più promettente, cioè quello per cui è più
piccola la somma fra i passi già fatti e una stima di quelli che restano. Per
ora la stima vale zero, quindi il programma non sa dove si trovi la meta ed
esplora in tutte le direzioni allo stesso modo.

```python
import heapq
from collections import deque

META = (1, 2, 3, 4, 5, 6, 7, 8, 0)
PARTENZA = (7, 2, 4, 5, 0, 6, 8, 3, 1)   # 0 e' la casella vuota


def mosse(s):
    """Gli stati raggiungibili spostando una tessera nella casella vuota."""
    v = s.index(0)
    r, c = divmod(v, 3)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            n = nr * 3 + nc
            t = list(s)
            t[v], t[n] = t[n], t[v]
            yield tuple(t)


visti, da_visitare = {META}, deque([META])      # la visita in ampiezza
while da_visitare:
    for t in mosse(da_visitare.popleft()):
        if t not in visti:
            visti.add(t)
            da_visitare.append(t)
print(f"posizioni raggiungibili dalla disposizione ordinata: {len(visti)}")


def cerca(stima):
    """Apre sempre lo stato con (passi fatti + stima di quelli che restano)
    piu' piccolo. Restituisce la lunghezza della soluzione e quanti stati
    ha dovuto guardare per trovarla."""
    # a somma pari esce per primo chi ha fatto meno passi: lo dice la tupla,
    # ed e' una scelta: cambiarla cambia quanti stati si aprono
    coda = [(stima(PARTENZA), 0, PARTENZA)]
    costo = {PARTENZA: 0}
    guardati = 0
    while coda:
        _, fatti, s = heapq.heappop(coda)
        if s == META:
            return fatti, guardati
        if fatti > costo[s]:          # gia' raggiunto per una strada migliore
            continue
        guardati += 1
        for t in mosse(s):
            if fatti + 1 < costo.get(t, 10**9):
                costo[t] = fatti + 1
                heapq.heappush(coda, (fatti + 1 + stima(t), fatti + 1, t))
    raise AssertionError("nessuna soluzione")


passi, senza_stima = cerca(lambda s: 0)
print(f"senza nessuna stima:  {passi} mosse, {senza_stima} stati guardati")
```

```text
posizioni raggiungibili dalla disposizione ordinata: 181440
senza nessuna stima:  20 mosse, 48389 stati guardati
```

Le posizioni raggiungibili sono la metà di $9!$: la visita conferma che si
raggiungono tutte le disposizioni in cui la corrispondenza fra parità e colore
è rispettata. La soluzione è lunga venti mosse, e per trovarla il programma ha
esaminato più di quarantottomila posizioni, oltre un quarto di quelle che il
rompicapo può raggiungere. Con la stima a zero, infatti, l’algoritmo apre
sempre lo stato più vicino alla partenza e si allarga in tutte le direzioni
allo stesso modo, come la ricerca in ampiezza. [La risposta è giusta, ma il
lavoro è enorme, perché l’algoritmo non sa in quale direzione stia
andando]{.pt-matita}.

## La stima di quanto manca

Il modo più efficace di accorciare la ricerca è darle una stima, calcolata
guardando uno stato, di quanto lavoro resta da lì alla fine. Una stima del
genere non garantisce niente, ma indica da che parte guardare per primo.

Questa stima si chiama **euristica**, dal greco, con il significato di «che
aiuta a trovare»; in informatica il termine indica una regola pratica che
orienta la ricerca. Alla stima si chiede di non esagerare: un’euristica si
dice **ammissibile** (*admissible*) quando non sovrastima mai, cioè quando il
lavoro che stima non supera mai quello effettivo.

Il programma del rompicapo, che apre sempre lo stato con la somma più piccola
fra i passi già fatti e la stima di quelli che restano, esegue l’algoritmo
**A\*** (si legge «a stella»). Lo hanno proposto nel 1968 tre autori, Peter
Hart, Nils Nilsson e Bertram Raphael {cite}`hart1968formal`.

`````{tab} Elementare

Un amico abita in cima a una torre, in una città che non conosci, e
dall’incrocio in cui ti trovi la torre si vede. Non sai quali strade ci
portino, né se siano a senso unico; conosci soltanto la direzione e la distanza
in metri in linea d’aria.

Dirigersi verso la torre a ogni incrocio non funziona. Se va bene, arrivi per
un percorso più lungo del necessario; se va male, ti trovi davanti a un muro,
con la torre dall’altra parte, e hai abbandonato le altre strade al primo
bivio.

Allora prendi un foglio e tieni aperte più strade insieme. Accanto a ogni punto
raggiunto scrivi due numeri, entrambi in metri: quelli che hai già percorso per
arrivarci e quelli che restano in linea d’aria. Poi prolunghi di un isolato la
strada con la somma più piccola, e solo quella.

Decide la somma, perché nessuno dei due numeri, da solo, basta: con i soli metri
percorsi ti allargheresti in cerchio come l’acqua del labirinto, con i soli
metri che restano torneresti contro il muro di prima. Con la somma i
quartieri dalla parte opposta restano bianchi sul foglio, e non ti sfugge la
strada corta che all’inizio sembrava andare nella direzione sbagliata.

Se hai fretta, puoi contare due volte i metri che restano: prolunghi meno strade
e arrivi prima, e la strada che trovi non è mai più lunga del doppio della più
corta.

Quando una riga del foglio raggiunge la casa dell’amico, non ti fermi: aspetti
che arrivi il suo turno, cioè che la sua somma sia la più piccola del foglio.
Chi si ferma alla prima strada che arriva si tiene quella, mentre più giù nel
foglio poteva essercene una più corta.

Se aspetti il turno, arrivi per la strada più corta perché la stima, cioè i
metri in linea d’aria, non supera mai i metri veri: le strade girano, la linea
d’aria no, e non succede mai che dica «due chilometri» dove la strada ne misura
uno e mezzo.

Supponi invece che qualcuno al bar ti dica dieci chilometri dove ce ne sono
due. La somma di quella strada diventa altissima, tu non la prolunghi più e
arrivi dall’amico per un’altra via. Non te ne accorgi nemmeno: sei arrivato,
una strada l’hai trovata, ma era più lunga del necessario. Una stima che
sbaglia per difetto fa perdere tempo; una stima che sbaglia per eccesso fa
perdere la strada giusta.

A volte arrivi a un incrocio già scritto sul foglio, con meno metri percorsi
della volta precedente: allora cancelli il numero vecchio, e quell’incrocio
torna fra quelli da prolungare. Questo non succede mai, invece, per un
incrocio da cui sei già ripartito, e il motivo sta ancora nella linea d’aria:
camminando per cento metri la distanza in linea d’aria si accorcia al massimo
di cento, quindi lungo una strada la somma non diminuisce mai.

Se a un incrocio portasse una via più corta di quella per cui ci sei arrivato,
un tratto di quella via sarebbe ancora sul foglio, in attesa del suo turno; e
poiché lungo una via la somma non diminuisce, quel tratto avrebbe una somma più
piccola, e il turno sarebbe toccato prima a lui. Quando arriva il turno di un
incrocio, dunque, ci sei già arrivato per la strada più corta.

La regola dei cento metri, però, può non valere anche per una stima che non
esagera mai. Se la stima fa un salto, per esempio se vale la linea d’aria a un
incrocio e zero a quello accanto, un punto da cui eri già ripartito può tornare
fra quelli da prolungare, e chi lo considera chiuso per sempre può ottenere
una strada più lunga.

Il foglio ha poi un difetto: ogni incrocio aperto vi resta scritto per
sempre. Per una città il foglio basta; per le strade di un paese intero
servirebbe un magazzino.

Allora lasci il foglio e riprendi il filo del labirinto, con un limite sulla
somma, poniamo di tre chilometri: segui una strada, e appena la sua somma
supera il limite torni indietro, annotando il valore che aveva raggiunto. Se
la casa non compare, guardi i valori annotati, per esempio tre chilometri e
due, tre e mezzo e quattro: il nuovo limite è il più piccolo fra questi, tre e
due, e riparti da capo.

Se alzassi il limite a quattro chilometri, accetteresti la prima strada che
arriva alla casa restando sotto i quattro, e non è detto che sia la più corta.
Se invece alzi il limite soltanto fino al più piccolo dei valori annotati, la
strada che trovi resta la più corta, per la stessa ragione del labirinto: il
giro precedente, con il limite più basso, non aveva trovato la casa. Questa
versione con il filo si chiama IDA\*.

`````

`````{tab} Superiore

Introduciamo una funzione $h(n) \ge 0$, l’euristica, che stima il costo del
cammino ottimo da $n$ alla meta, e la sommiamo al costo già sostenuto $g(n)$:

$$
f(n) = g(n) + h(n),
$$

dove $g(n)$ è il costo del cammino trovato finora dalla partenza a $n$; $f(n)$
è quindi la stima del costo totale del miglior cammino che passa per $n$.
L’algoritmo A\* espande sempre il nodo della frontiera con $f$ minimo.

In particolare, con $h \equiv 0$ A\* si riduce alla **ricerca a costo
uniforme** (*uniform-cost search*), cioè all’algoritmo di Dijkstra con
l’aggiunta di un test di arrivo. Quando i passi hanno costi diversi, è questa
ricerca, e non quella in ampiezza, a restituire il cammino di costo minimo. La
ricerca a costo uniforme è completa e ottima se ogni passo costa almeno
$\varepsilon > 0$; con passi a costo nullo può girare per sempre lungo
un ciclo di costo nullo. In tempo e in memoria richiede
$O(b^{1+\lfloor C^*/\varepsilon \rfloor})$, dove $C^*$ è
il costo della soluzione ottima; quando i passi sono piccoli rispetto a $C^*$,
questo valore supera di molto $b^d$ {cite}`russell2020artificial`.

All’estremo opposto, se si usa la sola stima, cioè $f(n) = h(n)$, si ottiene la
**ricerca best-first golosa** (*greedy best-first search*). Questa ricerca
punta direttamente alla meta e, quando la stima è buona, espande pochissimi
nodi; non è però ottima, e nella versione ad albero non è nemmeno completa,
perché può restare intrappolata in un minimo locale della stima.

Fra i due estremi si colloca A\* pesato {cite}`pohl1970heuristic`, con
$f(n) = g(n) + w\,h(n)$ e $w > 1$. Se $h$ è ammissibile, la soluzione trovata
costa al più $w\,C^*$, e in pratica spesso molto meno, mentre il numero di nodi
espansi si riduce di molto. Conviene quando non si dispone di un’euristica
ammissibile abbastanza informativa, oppure quando una buona soluzione ottenuta
subito vale più di una soluzione ottima ottenuta tardi
{cite}`russell2020artificial`.

Il vantaggio di A\* sulla ricerca a costo uniforme si misura con il **fattore
di ramificazione effettivo** (*effective branching factor*) $b^*$, cioè il
fattore di ramificazione che dovrebbe avere un albero uniforme di profondità
$d$ per contenere $N + 1$ nodi, dove $N$ è il numero di nodi espansi dalla
ricerca. In altri termini, il fattore è la radice dell’equazione

$$
N + 1 = 1 + b^* + (b^*)^2 + \cdots + (b^*)^d .
$$

Russell e Norvig usano al posto di $N$ il numero di nodi generati, e ottengono
valori un poco più alti {cite}`russell2020artificial`. Sul rompicapo delle otto
tessere, con $d = 20$, il fattore vale circa $1{,}64$ senza stima, $1{,}42$ con
le tessere fuori posto e $1{,}22$ con la distanza a isolati.

Con un’euristica consistente (la consistenza si definisce più avanti) A\* è
anche *ottimamente efficiente* (*optimally efficient*)
{cite}`dechter1985generalized`: ogni algoritmo che estende cammini a partire
dalla radice, usa la stessa euristica e garantisce una soluzione ottima deve
espandere tutti i nodi con $f(n) < C^*$, perché ciascuno di essi potrebbe
trovarsi su un cammino ottimo. A\* espande tutti questi nodi e, fra quelli
con $f(n) = C^*$, soltanto quelli che il criterio di spareggio gli fa estrarre
prima della meta. Ciò non toglie che A\* resti esponenziale, perché i nodi da
espandere possono essere in numero esponenziale.

A\* ha però lo stesso difetto della ricerca in ampiezza: conserva in memoria
tutti i nodi generati. Ne genera molti di meno, ma la memoria resta il primo
vincolo che si incontra. Sul
rompicapo delle otto tessere il problema non si manifesta; su quello delle
quindici, che ha diecimila miliardi di posizioni, sì.

Il rimedio consiste nel combinare A\* con l’approfondimento iterativo,
imponendo il limite sul valore di $f$ invece che sulla profondità. Il limite
non si alza a piacere: il nuovo limite è il più piccolo valore di $f$ che ha
superato il precedente. Senza questa regola la visita restituisce la prima
soluzione che sta sotto il limite, e questa può non essere ottima. L’algoritmo
che ne risulta è l’**IDA\*** di Richard Korf {cite}`korf1985depth`. Poiché la
sua memoria cresce come la profondità e non come il numero di nodi, è stato il
primo metodo di uso corrente in grado di trovare, in tempi e con una memoria
praticabili, soluzioni ottime di istanze del rompicapo delle quindici tessere
generate a caso.

In formule, l’ammissibilità richiede che $h$ non sovrastimi mai, cioè che
$h(n) \le h^*(n)$ per ogni $n$, dove $h^*(n)$ è il costo effettivo del cammino
ottimo da $n$ alla meta. Un’euristica ammissibile è quindi ottimista, e
garantisce che A\* restituisca una soluzione di costo minimo.

Per un grafo a costi non negativi la dimostrazione richiede poche righe.
Osserviamo anzitutto che A\* termina quando estrae dalla frontiera uno stato
di arrivo, e non quando lo genera: se bastasse generarlo, restituirebbe la
prima soluzione che incontra, che può non essere la più corta.

Supponiamo ora che A\* stia per restituire una soluzione peggiore di quella
ottima, il cui costo è $C^*$. Consideriamo, lungo il cammino ottimo, il primo
nodo $n$ che non è ancora stato espanso con il suo costo ottimo $g^*(n)$, cioè
con il costo del cammino ottimo dalla partenza a $n$. Questo nodo si trova
sulla frontiera, perché il suo predecessore sul cammino è stato espanso con il
proprio costo ottimo e lo ha generato con $g(n) = g^*(n)$. Il suo valore è
quindi $f(n) = g^*(n) + h(n) \le g^*(n) + h^*(n) = C^*$, un valore non
superiore a $C^*$ e perciò inferiore a quello della soluzione peggiore che A\*
sta per restituire. Ma allora A\* avrebbe estratto $n$ prima di quella
soluzione, perché estrae sempre il nodo con il valore minimo. Questa
contraddizione dimostra il risultato.

Tutto l’argomento si regge sulla condizione «primo nodo non ancora espanso con
il suo costo ottimo»: per un nodo, appartenere al cammino ottimo non basta,
occorre esservi arrivati percorrendo quel cammino, e soltanto per il primo di
questi nodi lo garantisce il predecessore. È anche il punto in cui è facile
sbagliare, perché la dimostrazione presuppone di poter tornare su uno stato già
espanso, se si scopre un cammino più corto per raggiungerlo: un nodo espanso la
prima volta con un costo troppo alto deve poter rientrare nella frontiera.

Il programma del rompicapo lo consente: è la riga che riscrive `costo[t]` e
rimette lo stato in coda. Una versione che marcasse gli stati come «fatti» e
non vi tornasse più potrebbe, con un’euristica soltanto ammissibile,
restituire una soluzione peggiore di quella ottima. Sul rompicapo, ad esempio,
con una stima costruita appositamente, ammissibile ma non consistente, una
versione del genere trova una soluzione di ventidue mosse invece che di venti.

Una proprietà leggermente più forte si chiama **consistenza** (*consistency*):
$h$ è consistente se, per ogni nodo $n$ e per ogni suo successore $n'$ ottenuto
con l’azione $a$, vale

$$
h(n) \le c(n, a, n') + h(n'),
$$

che è una disuguaglianza triangolare: la stima da un nodo non può superare il
costo di un passo verso un suo successore più la stima da quel successore.

Ogni euristica consistente che valga zero sugli stati finali è anche
ammissibile, mentre il viceversa non vale. La condizione sugli stati finali è
necessaria: la funzione costante $h \equiv 5$ soddisfa la disuguaglianza
triangolare su qualunque grafo a costi non negativi, ma non è ammissibile.

La consistenza offre una garanzia in più: i valori di $f$ non diminuiscono mai
lungo un cammino, perché passando da $n$ a un successore $n'$ si ha
$f(n') = g(n) + c(n, a, n') + h(n') \ge g(n) + h(n) = f(n)$. Ne segue che la
prima estrazione di uno stato avviene con il suo costo ottimo. Infatti, se $n$
venisse estratto con $g(n) > g^*(n)$, sul cammino ottimo verso $n$ ci sarebbe
un primo nodo $n'$ non ancora espanso con il suo costo ottimo, che si
troverebbe sulla frontiera con $g(n') = g^*(n')$; per la monotonia di $f$
lungo quel cammino varrebbe allora
$f(n') \le g^*(n) + h(n) < g(n) + h(n) = f(n)$, e A\* avrebbe estratto $n'$
prima di $n$. È quindi lecito marcare uno stato come chiuso alla prima
estrazione e non tornarvi più.

Ciò che conta è l’estrazione dalla frontiera, non la generazione. Uno stato si
può *generare* attraverso un cammino pessimo molto prima di generarlo
attraverso quello buono; succede anche con $h \equiv 0$, che è consistente ed è
l’euristica della ricerca a costo uniforme. Chiudere uno stato alla prima
generazione può quindi far restituire soluzioni peggiori dell’ottimo, e basta
che accada una volta sola perché la garanzia cada. Per questo esiste la riga
che riscrive `costo[t]`.

Sul rompicapo, con un’euristica consistente, questa riga non interviene mai, ma
i costi unitari da soli non bastano a garantirlo. Su un grafo qualunque a costi
unitari, anche con un’euristica consistente, uno stato si può generare prima da
un predecessore con $g$ più alto e poi da uno con $g$ più basso, quando i due
predecessori differiscono di un passo in $g$ e di due nella stima. Sul
rompicapo lo impedisce la struttura del grafo: ogni mossa porta il buco su una
casella dell’altro colore, quindi il grafo degli stati è bipartito, e due
cammini verso lo stesso stato differiscono di un numero pari di passi; inoltre,
a parità di $f$, la tupla fa uscire per primo il nodo che ne ha fatti meno. La
riga interviene quando i passi hanno costi diversi o quando il grafo ha cicli
dispari, e serve a gestire il caso generale.

Le due euristiche del rompicapo sono entrambe consistenti, e valgono zero sullo
stato di arrivo.

La consistenza permette anche di stabilire quale fra due euristiche convenga.
Se $h_1$ e $h_2$ sono consistenti e $h_2(n) \ge h_1(n)$ per ogni $n$, si dice
che $h_2$ **domina** $h_1$, e A\* con $h_2$ non espande mai un nodo che A\* con
$h_1$ non espanda, salvo i nodi con $f(n) = C^*$, per i quali decide il
criterio di spareggio. Infatti con un’euristica consistente A\* espande
certamente ogni nodo con $g^*(n) + h(n) < C^*$, perché lungo il cammino ottimo
verso quel nodo $f$ resta sotto $C^*$ e la prima estrazione avviene con il
costo ottimo; e non espande nessun nodo con $g^*(n) + h(n) > C^*$. Infine
l’insieme dei nodi con $h_2(n) < C^* - g^*(n)$ è contenuto in quello dei nodi
con $h_1(n) < C^* - g^*(n)$.

Con la sola ammissibilità l’argomento cade: un nodo con $g^*(n) + h(n) < C^*$
può non venire mai espanso, se il cammino per raggiungerlo passa da nodi con
$f > C^*$.

`````

In una forma o nell’altra, A\* si trova in quasi tutti i sistemi che cercano un
percorso: nei robot che attraversano una stanza, nei personaggi dei videogiochi
che aggirano un muro e nei navigatori stradali. Questi ultimi lo affiancano ai
costi calcolati in anticipo, perché su una rete di milioni di incroci A\* da
solo non basterebbe.

Le due euristiche classiche per il rompicapo delle otto tessere si ricavano con
lo stesso procedimento, che è uno dei principali per costruirne una: si prende
il problema e gli si tolgono alcune regole, un’operazione che si chiama
**rilassamento** (*relaxation*). Nel rompicapo vero una tessera si può spostare
soltanto in una casella adiacente, e soltanto se quella casella è vuota.

Se si elimina la seconda regola, una tessera può spostarsi in qualunque casella
adiacente, anche occupata, e il costo per rimettere tutto in ordine è la somma
delle distanze di ciascuna tessera dal suo posto, contate in passi orizzontali
e verticali. Ad esempio, una tessera che si trova a due colonne e una riga dal
suo posto contribuisce con tre passi. Questa somma si chiama **distanza a
isolati**, perché è il modo in cui si misurano i percorsi in una città a
scacchiera, dove non si può tagliare in diagonale; nei testi si trova più
spesso con il nome inglese di **distanza di Manhattan**.

Se si eliminano tutte e due le regole, una tessera può raggiungere qualunque
casella con una sola mossa, e il costo è semplicemente il numero di tessere
fuori posto. Queste sono le due stime che il programma mette a confronto.

Il rilassamento offre una garanzia precisa: il costo esatto di un problema con
meno regole non può superare quello del problema vero, perché ogni mossa
permessa nel problema vero resta permessa, e se ne aggiungono altre. Il costo
esatto del problema rilassato è quindi un’euristica ammissibile per
costruzione, senza bisogno di verificarlo caso per caso.

Lo stesso argomento garantisce anche una proprietà più forte, la
*consistenza*: a ogni passo la stima non diminuisce più del costo del passo,
come accade alla distanza in linea d’aria, che dopo cento metri di cammino si è
accorciata al massimo di cento. Il costo esatto di qualunque problema rispetta
questa proprietà, perché raggiungere la meta in due tappe non può costare meno
del cammino migliore (è la disuguaglianza triangolare). Inoltre ogni mossa del
problema vero è anche una mossa del problema rilassato, dove costa al più
altrettanto, e quindi la proprietà vale anche per i passi del problema vero.

Il rilassamento è utile, però, solo se il problema rilassato si risolve senza
ricerca. Nel rompicapo basta sommare, tessera per tessera, un numero di passi,
e calcolare la stima costa poco per ogni stato che la ricerca esamina.

Eliminare regole non è l’unico modo di costruire un’euristica ammissibile. Il
massimo fra più euristiche ammissibili è ancora ammissibile, e vale almeno
quanto ciascuna di esse. Un altro modo è una tabella preparata in anticipo,
detta *pattern database*: contiene il costo esatto di una parte del problema,
per esempio la sistemazione di poche tessere con le altre considerate
indistinguibili, e la ricerca usa quel costo come stima. Sul rompicapo delle
quindici tessere, con tabelle costruite in modo da poter essere sommate, il
numero di nodi generati si riduce di un fattore diecimila rispetto alla
distanza a isolati {cite}`russell2020artificial`.

```python
def fuori_posto(s):
    """Quante tessere non sono al loro posto (la casella vuota non conta)."""
    return sum(1 for i, v in enumerate(s) if v and v != META[i])


def a_isolati(s):
    """Per ogni tessera, di quanti passi in orizzontale e in verticale
    e' lontana dal suo posto."""
    d = 0
    for i, v in enumerate(s):
        if v:
            g = META.index(v)
            d += abs(i // 3 - g // 3) + abs(i % 3 - g % 3)
    return d


def fattore_effettivo(aperti, d):
    """La b per cui un albero uniforme profondo d ha aperti + 1 nodi, cioè
    1 + b + b**2 + ... + b**d = aperti + 1, trovata per bisezione."""
    basso, alto = 1.0, 10.0
    for _ in range(60):
        b = (basso + alto) / 2
        if sum(b ** i for i in range(d + 1)) < aperti + 1:
            basso = b
        else:
            alto = b
    return basso


risultati = {"nessuna stima": (passi, senza_stima)}
for nome, stima in (("tessere fuori posto", fuori_posto),
                    ("distanza a isolati", a_isolati)):
    risultati[nome] = cerca(stima)
    passi, guardati = risultati[nome]
    print(f"{nome:22} {passi} mosse, {guardati:5d} stati guardati"
          f"   ({senza_stima / guardati:5.1f} volte meno)")
print("fattore di ramificazione effettivo:")
for nome, (passi, guardati) in risultati.items():
    print(f"  {nome:20} b* = {fattore_effettivo(guardati, passi):.2f}")
```

```text
tessere fuori posto    20 mosse,  3666 stati guardati   ( 13.2 volte meno)
distanza a isolati     20 mosse,   282 stati guardati   (171.6 volte meno)
fattore di ramificazione effettivo:
  nessuna stima        b* = 1.64
  tessere fuori posto  b* = 1.42
  distanza a isolati   b* = 1.22
```

La risposta non cambia: la soluzione è di venti mosse in tutti e tre i casi,
perché tutte e tre le stime sono ottimiste, e nessuna porta fuori strada.
Cambia soltanto il numero di stati esaminati: quarantottomila senza stima,
tremilaseicento con la stima più grossolana, duecentottantadue con quella più
fine.

Il fattore di ramificazione effettivo riassume lo stesso risultato in un solo
numero: indica quanti figli dovrebbe avere ogni nodo di un albero regolare
profondo venti livelli per contenere tanti stati quanti ne sono stati
esaminati. Senza stima vale 1,64, con la distanza a isolati scende a 1,22.

I conteggi, però, non dicono dove si trovino le posizioni esaminate, e
proprio questo distingue la ricerca con la stima da quella senza. Per vederlo
disegniamo ogni posizione aperta su un piano, con in orizzontale i passi già
fatti per raggiungerla e in verticale la distanza a isolati che le resta dalla
meta ({numref}`fig-frontiera`). Si noti che la grandezza in verticale è la
stessa nei due riquadri, anche in quello della ricerca senza stima, che pure
non la usa.

```{figure} ../figures/frontiera-che-si-allarga.svg
:name: fig-frontiera
:alt: "Due riquadri affiancati con lo stesso piano: in orizzontale i passi già fatti dalla partenza, in verticale la stima di quanto la posizione disti ancora dalla meta, contata a isolati. In ciascuno una riga obliqua segna le venti mosse della soluzione. Le posizioni che la ricerca apre si accendono a poco a poco. A sinistra, «senza stima», si accendono dappertutto, e la maggior parte finisce sopra la riga obliqua, cioè in posizioni per cui i passi fatti più quelli stimati superano già il costo della soluzione; il contatore sotto arriva a 48.389. A destra, «con la distanza a isolati», si accendono soltanto lungo una fascia stretta che segue la riga obliqua e non la supera mai, e il contatore si ferma a 282."
:width: 100%

La stessa ricerca, sullo stesso rompicapo, senza e con la stima. La riga
obliqua rappresenta la soluzione: è la fila dei punti in cui i passi fatti e i
passi stimati sommano a venti, quante sono le mosse della strada giusta. Per
una posizione che sta sopra la riga, i passi già fatti più quelli stimati
superano la lunghezza dell’intera soluzione, e aprirla è tempo perso. Senza la
stima la ricerca apre di continuo posizioni di questo tipo; con la stima non ne
apre nessuna, e questa è la garanzia di A\*.
```

L’effetto della stima, dunque, non è far esaminare *un po’ meno dappertutto*:
la stima impedisce alla ricerca di salire sopra la riga obliqua della
soluzione. Senza la stima l’algoritmo confronta soltanto i passi
fatti, non c’è nessuna riga da non superare, e ogni posizione vale quanto
qualunque altra alla stessa distanza dalla partenza.

Fra le due stime si sceglie guardando le loro definizioni: la distanza a
isolati vale sempre almeno quanto il numero di tessere fuori posto, perché ogni
tessera fuori posto dista almeno un passo dalla casella in cui dovrebbe stare.
Si dice allora che la distanza a isolati *domina* il numero di tessere fuori
posto. Quando entrambe le stime sono consistenti, come in questo caso, A\* con
la stima dominante non apre mai più stati che con l’altra, a meno degli
spareggi fra stati con la stessa somma.

La ragione è che A\* deve aprire tutti gli stati per cui i passi fatti più la
stima restano sotto il costo della soluzione: finché quella somma resta sotto,
non si può escludere che da lì passi una strada più corta, e l’algoritmo deve
andare a controllare. Una stima più alta rende più piccolo questo insieme di
stati. In definitiva, [una buona euristica è la stima più alta che non superi
mai il valore vero e si calcoli in fretta]{.pt-matita}. La stima perfetta, cioè
la distanza vera, farebbe aprire soltanto gli stati che si trovano su un
cammino ottimo, ma calcolarla vorrebbe dire aver già risolto il problema.

Resta da capire che cosa si guadagna con la consistenza, e per vederlo
togliamo questa proprietà. La stima *a salti* vale la distanza a isolati quando
le tessere fuori posto sono in numero pari, e zero quando sono in numero
dispari. È ammissibile, perché non supera mai la distanza a isolati, che è a sua
volta ammissibile; non è però consistente, perché fra due posizioni vicine può
saltare da zero a una ventina di passi.

Il codice ripete la ricerca con due interruttori: il primo stabilisce se uno
stato già aperto si può riaprire quando si trova una strada più corta per
raggiungerlo, il secondo quale stato esce per primo dalla coda a parità di
somma.

```python
def cerca_variante(stima, riapre=True, verso_la_meta=False):
    """Come cerca, con due interruttori: se uno stato gia' aperto si puo'
    riaprire, e chi esce per primo a parita' di somma (con verso_la_meta
    chi ha fatto piu' passi, altrimenti chi ne ha fatti meno)."""
    segno = -1 if verso_la_meta else 1
    coda = [(stima(PARTENZA), 0, PARTENZA)]
    costo, chiusi, guardati = {PARTENZA: 0}, set(), 0
    while coda:
        _, chiave, s = heapq.heappop(coda)
        fatti = segno * chiave
        if s == META:
            return fatti, guardati
        if fatti > costo[s] or s in chiusi:
            continue
        guardati += 1
        if not riapre:
            chiusi.add(s)               # aperto una volta, chiuso per sempre
        for t in mosse(s):
            if t not in chiusi and fatti + 1 < costo.get(t, 10**9):
                costo[t] = fatti + 1
                heapq.heappush(coda, (fatti + 1 + stima(t),
                                      segno * (fatti + 1), t))
    raise AssertionError("nessuna soluzione")


def a_salti(s):
    """La distanza a isolati se le tessere fuori posto sono in numero pari,
    zero altrimenti: non esagera mai, ma salta."""
    return a_isolati(s) if fuori_posto(s) % 2 == 0 else 0


for nome, stima in (("distanza a isolati", a_isolati),
                    ("stima a salti", a_salti)):
    for riapre in (True, False):
        passi, guardati = cerca_variante(stima, riapre=riapre)
        print(f"{nome:18} {'riapre' if riapre else 'non riapre':10} "
              f"{passi} mosse, {guardati:5d} stati guardati")
print("a somma pari esce per primo chi ha fatto più passi:")
for nome, stima in (("tessere fuori posto", fuori_posto),
                    ("distanza a isolati", a_isolati)):
    passi, guardati = cerca_variante(stima, verso_la_meta=True)
    print(f"  {nome:20} {passi} mosse, {guardati:5d} stati guardati")
```

```text
distanza a isolati riapre     20 mosse,   282 stati guardati
distanza a isolati non riapre 20 mosse,   282 stati guardati
stima a salti      riapre     20 mosse,  1804 stati guardati
stima a salti      non riapre 22 mosse,  2880 stati guardati
a somma pari esce per primo chi ha fatto più passi:
  tessere fuori posto  20 mosse,  2312 stati guardati
  distanza a isolati   20 mosse,    93 stati guardati
```

Con la distanza a isolati, che è consistente, chiudere ogni stato la prima
volta che lo si apre non fa perdere nulla. Con la stima a salti la versione
che riapre gli stati trova la soluzione di venti mosse, mentre quella che li
chiude ne trova una di ventidue: qualche stato è stato chiuso quando lo si era
raggiunto per una strada più lunga, e una volta chiuso il suo costo non si
corregge più.

Il secondo interruttore mostra un altro effetto, che i conteggi precedenti non
rivelavano: a parità di somma, la scelta dello stato che esce per primo cambia
di molto il numero di stati esaminati. Il programma del rompicapo fa uscire
quello che ha fatto meno passi; se esce per primo quello che ne ha fatti
di più, cioè quello più vicino alla meta, gli stati esaminati scendono da 3.666
a 2.312 con le tessere fuori posto e da 282 a 93 con la distanza a isolati,
sempre con una soluzione di venti mosse.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Si può cercare a tentoni in due modi. Il primo è allagare il labirinto un
  metro alla volta, cioè la ricerca in ampiezza: trova la strada più corta, ma
  richiede una memoria enorme. Il secondo è seguire un corridoio fino in fondo
  con un filo dietro di sé, cioè la ricerca in profondità: il filo occupa
  pochissima memoria, ma la strada trovata può essere assurdamente lunga.
  Dove poi i corridoi girano in tondo non si esce più, a meno di segnare i
  bivi già visitati, perdendo così il risparmio di memoria.
- I due modi si combinano procedendo con il filo, ma con un limite che si alza
  a ogni giro. Rifare ogni volta i primi tratti richiede poco lavoro, perché i
  bivi vicini all’inizio sono pochissimi rispetto a quelli lontani, e in cambio
  si conservano la poca memoria del filo e la garanzia dell’acqua.
- Il difetto più grave della ricerca a tentoni è che cerca dappertutto con lo
  stesso impegno, anche dalla parte sbagliata; il consumo di memoria viene
  dopo.
- Ciò che riduce di più il lavoro è una stima di quanto manca,
  cioè un’euristica, come la distanza in linea d’aria dalla torre in cui abita
  l’amico. La stima non dice quale strada prendere, ma soltanto da che parte
  guardare per primo. A\* tiene aperte più strade e prolunga sempre quella in
  cui i metri percorsi più la stima danno la somma più piccola; quando il
  foglio non basta, IDA\* fa lo stesso con il filo e un limite sulla somma.
- La stima non deve mai superare il valore vero: una stima così si dice
  ammissibile. Se sbaglia per difetto si esamina qualche strada di troppo; se
  sbaglia per eccesso si scarta la strada buona e si arriva per una strada più
  lunga, senza nemmeno accorgersene. Se poi la stima fa un salto da un incrocio
  a quello accanto, chi non torna mai sui propri passi può arrivare per una
  strada più lunga anche con una stima che non esagera.
- Una stima si costruisce togliendo regole al problema: un problema con meno
  regole, risolto esattamente, non può costare più di quello vero, quindi la
  sua soluzione è automaticamente una stima che non esagera.
- Sul rompicapo delle otto tessere le posizioni esaminate sono 48.389 senza
  stima, 3.666 con la stima grossolana e 282 con quella fine. La risposta è la
  stessa in tutti e tre i casi: venti mosse.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La ricerca in ampiezza e quella in profondità differiscono per la disciplina
  della frontiera (coda o pila). La ricerca in ampiezza è completa e ottima a
  costi uniformi, ma tiene in memoria $O(b^d)$ nodi, ed è questo il vincolo più
  stretto; la ricerca in profondità ne tiene $O(bm)$, ma non è né completa né
  ottima. L’approfondimento iterativo le combina: genera al più $b/(b-1)$
  volte i nodi di una visita sola, con una memoria $O(bd)$
  {cite}`korf1985depth`.
- A\* {cite}`hart1968formal` espande il nodo con $f(n) = g(n) + h(n)$ minimo.
  Con $h$ ammissibile ($h \le h^*$, cioè ottimista) restituisce una soluzione
  di costo minimo, purché possa tornare su uno stato già espanso quando trova
  un cammino più corto per raggiungerlo. Con $h$ consistente
  ($h(n) \le c(n,a,n') + h(n')$, una disuguaglianza triangolare) i valori di
  $f$ non decrescono lungo un cammino, e ogni stato, la prima volta che viene
  estratto dalla frontiera, ha già il suo costo ottimo; conta l’estrazione e
  non la generazione, perché uno stato si può generare attraverso un cammino
  pessimo molto prima che attraverso quello buono. Con un’euristica
  ammissibile e non consistente, chiudere gli stati alla prima estrazione
  produce sul rompicapo una soluzione di ventidue mosse invece che di venti.
- Con $f = h$ si ottiene la ricerca golosa, che non è ottima e, nella versione
  ad albero, nemmeno completa; con $f = g + w\,h$ e $w > 1$, A\* pesato
  restituisce soluzioni di costo al più $w\,C^*$. IDA\* sostituisce la
  frontiera con un limite su $f$, e la sua memoria cresce come la profondità.
- Le euristiche ammissibili si costruiscono rilassando il problema: il costo
  esatto di un problema con meno vincoli è un limite inferiore del costo del
  problema vero, quindi è ammissibile per costruzione, ed è utile se il
  problema rilassato si risolve senza ricerca. Le due euristiche del rompicapo
  (tessere fuori posto, distanza a isolati) corrispondono ai rilassamenti che
  eliminano rispettivamente due vincoli e uno.
- Fra due euristiche consistenti, quella che non è mai minore dell’altra la
  domina, e A\* con l’euristica dominante non espande mai più nodi che con
  l’altra (salvo i nodi con $f = C^*$, per i quali decide il criterio di
  spareggio). L’ipotesi è la consistenza, e non la sola ammissibilità, perché
  la dimostrazione si basa sul fatto che «ogni nodo con $f(n) < C^*$ viene
  certamente espanso», che vale sotto consistenza. Sul rompicapo delle otto
  tessere A\* espande 48.389 nodi con $h \equiv 0$, 3.666 con le tessere fuori
  posto e 282 con la distanza a isolati, sempre con la stessa soluzione ottima
  (20 mosse).
```

`````
