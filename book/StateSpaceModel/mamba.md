---
titolo_ricerca: "Mamba: selezione e scan negli state space model"
descrizione: "Come Mamba rende selettivo lo state space model, perché usa uno
  scan adatto all'hardware della GPU, com'è fatto il blocco e che cosa ottiene."
---
# Mamba: selezione e scan

S4 e i suoi successori con matrice diagonale trasformano un sistema continuo,
attraverso la discretizzazione, in una ricorrenza lineare con uno stato di
dimensione fissa. A ogni passo lo stato si aggiorna combinando lo stato
precedente con l'ingresso,
$\mathbf{h}_t = \bar{\mathbf{A}}\,\mathbf{h}_{t-1} + \bar{\mathbf{B}}\,x_t$,
e l'uscita si ricava dallo stato, $y_t = \mathbf{C}\,\mathbf{h}_t$. La stessa
ricorrenza si calcola passo per passo quando si genera e come convoluzione
quando si addestra. Questi modelli sono potenti e collegano anche posizioni
molto lontane della sequenza, ma hanno un limite di fondo: sono
**invarianti nel tempo**.

Un SSM *lineare e invariante nel tempo* (LTI) applica le stesse tre regole a
ogni passo: la stessa $\bar{\mathbf{A}}$ per il decadimento dello stato, la
stessa $\bar{\mathbf{B}}$ per l'ingresso e la stessa $\mathbf{C}$ per l'uscita.
Da questa invarianza S4 ricava la forma convoluzionale, con un unico filtro
$\bar{\mathbf{K}}$ valido per tutta la sequenza. Dalla stessa invarianza viene
però anche il suo limite: poiché l'aggiornamento dello stato non dipende da ciò
che entra, il modello non può decidere, in base al contenuto, che cosa
trattenere e che cosa lasciar cadere.

Mamba, proposto da Albert Gu e Tri Dao alla fine del 2023 {cite}`gu2023mamba`,
rende l'SSM **selettivo** (*selective*): le regole della ricorrenza dipendono
da ciò che entra, e il modello può così decidere, parola per parola, che cosa
propagare e che cosa dimenticare. Lo stesso passaggio, da regole fisse a regole
che dipendono dall'ingresso, compariva nella {doc}`sezione sulla scrittura in
memoria </AttenzioneLineare/scrivere-nella-memoria>` dell'attenzione lineare,
dove distingueva un decadimento fissato una volta per tutte (RetNet) da un
decadimento che la parola in arrivo ricalcola a ogni passo (Mamba-2). In quella
sezione ci si arrivava dall'attenzione, qui ci si arriva dai sistemi dinamici.

## La selettività (S6)

Il nucleo di Mamba è un SSM come S4, ma con regole scelte, parola per parola,
da ciò che entra: gli autori lo chiamano **S6**. La sigla abbrevia «S4 con un
meccanismo di selezione, calcolato con uno scan», e non indica il successore di
S5, che è un modello sviluppato da un altro gruppo.

Se le regole cambiano a ogni parola, [il sistema non è più invariante nel tempo
e non ha più un filtro unico]{.pt-matita}. Di conseguenza non si può più usare
la convoluzione, la forma che calcolava tutta la sequenza in una volta sola e
rendeva veloce l'addestramento di S4. Per calcolare in parallelo servirà un
altro procedimento, lo *scan*. Prima di arrivarci, vediamo come la selezione
agisce sullo stato e che cosa si guadagna rinunciando alla convoluzione.

`````{tab} Elementare

All'ingresso di un locale ci sono due modi di far entrare le persone. Il primo è
il tornello, che tratta allo stesso modo chiunque arrivi e dà a tutti la stessa
spinta in avanti. Il secondo è un **buttafuori**, che guarda in faccia la
persona che ha davanti e decide sul momento. Un SSM invariante nel tempo è il
tornello; Mamba è il buttafuori. Da una faccia all'altra il buttafuori cambia
tre cose: quanto di quella persona gli resta in mente, quanto di ciò che
ricorda tira fuori al momento giusto, e il tempo che le dedica.

Il buttafuori, però, non cambia mai la velocità con cui i ricordi gli
sbiadiscono col passare del tempo. Poiché questa velocità è fissa, quanto
dimentica dipende soltanto dal tempo che dedica a ciascuno. Quando si ferma a
lungo con qualcuno, quella persona gli resta bene impressa, e intanto il
ricordo delle facce viste prima si fa molto più debole. Quando invece fa
passare qualcuno in un lampo, quella persona non lascia traccia, e i ricordi
che aveva già restano com'erano. Regolando soltanto questo tempo, il
buttafuori ottiene così tutte e due le cose che gli servono: «di questo mi
ricorderò» e «questo non l'ho nemmeno visto». Il tempo che dedica a ciascuno è
l'intervallo $\Delta$ della vasca, e Mamba lo sceglie a ogni parola.

Saper scegliere rende possibile un tipo di ragionamento che un tornello non
potrà mai fare, quello che dipende dal contenuto. Considera un gioco in cui, in
mezzo a un fiume di parole minuscole, si devono copiare soltanto quelle scritte
in maiuscolo: per giocare bisogna decidere, parola per parola, se quella parola
va tenuta o scartata. Un sistema che tratta tutti i token allo stesso modo non
ci riesce; un sistema che sa scegliere, sì.

La scelta si fa sentire anche sulla fila che aspetta fuori. Un tornello si
regola la mattina, a locale vuoto, e quella regolazione sola vale per tutti
quelli che arriveranno: per questo la fila si potrebbe smaltire a blocchi. Le
decisioni del buttafuori, invece, non esistono prima che la persona gli arrivi
davanti, e non c'è nessuna regolazione da preparare in anticipo. Ciascuna
dipende soltanto da una faccia, ma i ricordi si accumulano nell'ordine in cui
le facce si presentano: per smaltire la fila in parallelo serve quindi un
procedimento diverso, lo scan.

`````

`````{tab} Superiore

In un SSM LTI i parametri $(\bar{\mathbf{A}}, \bar{\mathbf{B}}, \mathbf{C},
\Delta)$ sono costanti lungo la sequenza. Mamba li rende **funzioni
dell'ingresso**. Indichiamo con $\mathbf{x}_t$ l'attivazione al passo $t$ e con
$N$ la dimensione dello stato dell'SSM per ciascun canale; i parametri che
dipendono dall'ingresso sono

$$
\mathbf{B}_t = \mathrm{Linear}_N(\mathbf{x}_t),
\qquad
\mathbf{C}_t = \mathrm{Linear}_N(\mathbf{x}_t),
\qquad
\Delta_t = \mathrm{softplus}\!\big(p + \mathrm{Linear}_1(\mathbf{x}_t)\big),
$$

dove $\mathrm{Linear}_N$ proietta $\mathbf{x}_t$ in un vettore di dimensione
$N$, $p$ è il bias appreso del canale (uno per canale, quindi un vettore in
tutto) e $\mathrm{softplus}(z) = \log(1 + e^z)$ garantisce un passo
$\Delta_t > 0$. I vettori $\mathbf{B}_t$ e $\mathbf{C}_t$ conservano la
maiuscola delle matrici $\mathbf{B}$ e $\mathbf{C}$ da cui discendono, come in
tutta la letteratura. Nell'implementazione $\mathrm{Linear}_1$ è una
proiezione di rango basso verso tutti i canali, in modo che ogni canale abbia
il proprio passo; la formula ne riporta la componente relativa a un singolo
canale.

La matrice $\mathbf{A}$, diagonale, resta un parametro fisso, che non dipende
dal token. Tuttavia la discretizzazione porta $\Delta_t$ *dentro* la
transizione. Con lo *zero-order hold*, che nella {doc}`sezione sui sistemi
dinamici </StateSpaceModel/dai-sistemi-dinamici-a-s4>` ha dato
$\bar{\mathbf{A}} = \exp(\Delta \mathbf{A})$, il sistema diventa

$$
\bar{\mathbf{A}}_t = \exp(\Delta_t\, \mathbf{A}),
\qquad
\mathbf{h}_t = \bar{\mathbf{A}}_t\, \mathbf{h}_{t-1} + \bar{\mathbf{B}}_t\, x_t,
\qquad
y_t = \mathbf{C}_t^{\top} \mathbf{h}_t,
$$

dove $\bar{\mathbf{A}}_t$ è la transizione discreta al passo $t$ e
$\bar{\mathbf{B}}_t = \Delta_t \mathbf{B}_t$ è il termine di ingresso, entrambi
ottenuti da $\Delta_t$. La ricorrenza è scritta per un singolo canale: $x_t$ è
la componente dell'attivazione $\mathbf{x}_t$ su quel canale, ed è quindi un
numero.

Il passo $\Delta_t$ dipende da $\mathbf{x}_t$; di conseguenza anche
$\bar{\mathbf{A}}_t$ dipende di fatto dai dati, pur partendo da una
$\mathbf{A}$ fissa. Poiché $\mathbf{A}$ ha elementi negativi (Mamba la
parametrizza come $-\exp(\cdot)$), un $\Delta_t$ grande azzera quasi del tutto
lo stato ($\bar{\mathbf{A}}_t \to \mathbf{0}$) e fa entrare con forza il token
corrente; un $\Delta_t$ vicino a zero lascia lo stato quasi immutato
($\bar{\mathbf{A}}_t \to \mathbf{I}$) e ignora il token
($\bar{\mathbf{B}}_t \to \mathbf{0}$) {cite}`gu2023mamba`.

Il ruolo di $\Delta_t$ si vede bene nel caso più piccolo. Siano $N = 1$,
$A = -1$, $B = 1$ e $\Delta_t = \mathrm{softplus}(s_t)$, dove $s_t$ è la
proiezione del token. La discretizzazione ZOH dà allora
$\bar{A}_t = e^{-\Delta_t} = 1 - \sigma(s_t)$ e
$\bar{B}_t = 1 - e^{-\Delta_t} = \sigma(s_t)$, dove $\sigma$ è la sigmoide, e
quindi

$$
h_t = (1 - g_t)\, h_{t-1} + g_t\, x_t, \qquad g_t = \sigma(s_t),
$$

cioè un cancello di interpolazione come quelli delle RNN a cancelli (è il
Teorema 1 dell'articolo). Con $g_t \to 1$ lo stato si azzera e vi si scrive
$x_t$; con $g_t \to 0$ lo stato resta com'è e $x_t$ viene ignorato. Si noti che
l'identità richiede lo ZOH applicato anche a $B$. Con la semplificazione di
Eulero usata nell'implementazione, $\bar{B}_t = \Delta_t$, la somma dei due
coefficienti non vale più uno.

Con la selettività si perde l'invarianza nel tempo. Non esiste più un unico
kernel $\bar{\mathbf{K}} = (\mathbf{C}\bar{\mathbf{B}},\,
\mathbf{C}\bar{\mathbf{A}}\bar{\mathbf{B}},\, \dots)$, perché
$\bar{\mathbf{A}}_t, \bar{\mathbf{B}}_t, \mathbf{C}_t$ cambiano a ogni passo, e
la forma convoluzionale scompare. Resta la forma ricorrente, e con essa il
problema di come addestrarla in parallelo.

`````

Il vantaggio della selettività è quello che gli autori chiamano *ragionamento
basato sul contenuto* (*content-based reasoning*). Un compito che lo mette alla
prova è il *selective copying*, in cui il modello deve ricopiare alcune parole
di una sequenza e ignorare tutte le altre. Nella versione classica del compito
le parole da copiare si trovano a distanze fisse, e un SSM invariante nel tempo
lo risolve contando il tempo, con un filtro della lunghezza giusta. Il
selective copying rende casuali le distanze, e questa scorciatoia non funziona
più.

In questo compito il nucleo di S4, senza il blocco che lo circonda, si ferma al
18 per cento di risposte esatte, e dentro i blocchi di H3 o di Mamba arriva a
circa il 57. Il nucleo selettivo raggiunge il 97 anche da solo, e supera il 99
dentro un blocco {cite}`gu2023mamba`.

Lo stesso vantaggio compare nel compito delle *induction heads*
{cite}`olsson2022induction`, le teste di induzione incontrate fra i
{doc}`grandi modelli linguistici </Transformers/llm>`. Sono il meccanismo con
cui un modello, dopo aver visto una volta lo schema «A è seguito da B», quando
incontra di nuovo A prosegue con B. Per farlo bisogna collegare il presente a
un preciso episodio del passato, cioè scegliere *che cosa* propagare. Addestrato
su sequenze di 256 token, Mamba risolve il compito senza errori fino a un
milione di token, cioè su sequenze circa quattromila volte più lunghe; nessuno
degli altri modelli provati va oltre il doppio della lunghezza di
addestramento.

La selettività svolge lo stesso ruolo che nella {doc}`sezione sulla scrittura
in memoria </AttenzioneLineare/scrivere-nella-memoria>` avevano i gate di
dimenticanza calcolati dai dati. Il legame è preciso: nel caso più piccolo la
ricorrenza di Mamba è una cella a cancello, come quelle delle RNN (Teorema 1
dell'articolo).

## Lo scan hardware-aware

Rinunciare alla convoluzione sembra un disastro per l'efficienza, perché era la
convoluzione a rendere rapido l'addestramento di S4. La ricorrenza lineare,
però, ha una proprietà che le ricorrenze non lineari non hanno, come anticipava
la {doc}`sezione sui modelli di
sequenza </NaturalLanguageProcessing/modelli-sequenza>`: componendo due passi
si ottiene ancora un passo dello stesso tipo, fatto di un fattore che
moltiplica lo stato e di un termine che si aggiunge. Applicare $h \mapsto a_1
h + b_1$ e poi $h \mapsto a_2 h + b_2$ equivale infatti ad applicare $h \mapsto
(a_2 a_1)\,h + (a_2 b_1 + b_2)$, e fondere due passi si riduce a due
moltiplicazioni e una somma. In una ricorrenza non lineare, come $h \mapsto
\tanh(w\,h + u_t)$, la composta di due passi non ha una forma così compatta, e
fonderli non fa risparmiare calcoli: per valutarla bisogna comunque applicare i
passi uno dopo l'altro.

Questa proprietà prende il nome di *chiusura*, e le si affianca
l’**associatività**, che vale per qualunque composizione di funzioni:
raggruppare i passi in un modo o in un altro dà lo stesso risultato. Insieme,
[le due proprietà permettono di fondere i passi a coppie, poi a gruppi di
quattro, poi di otto]{.pt-matita}, invece di percorrerli uno dopo l'altro da
sinistra a destra.

Il procedimento che ne risulta si chiama *parallel scan*, dove lo «scan» è la
passata che percorre la sequenza accumulando i risultati parziali. Procedendo
in fila, $L$ passi richiedono $L$ turni, uno dopo l'altro. Raddoppiando a ogni
turno la dimensione dei gruppi ne bastano circa $\log_2 L$, cioè una decina per
mille passi, e una sequenza lunga il doppio richiede un turno soltanto in più.

Il lavoro totale, invece, non diminuisce: nella versione più semplice cresce di
un fattore $\log_2 L$, e in quella più efficiente resta dell'ordine di $L$,
come nella versione sequenziale. È il compromesso tipico del calcolo parallelo:
si eseguono almeno altrettanti calcoli, e in cambio si attende meno.

Anche senza la convoluzione, dunque, il calcolo resta parallelo: a ogni turno
lavorano migliaia di core della GPU. Sono però i core generici, non le unità
dedicate alla moltiplicazione di matrici, i *tensor core*, ed è da qui che
partirà Mamba-2.

La {numref}`fig-scan-parallelo` confronta le due strade contando i turni che
ciascuna richiede.

```{figure} ../figures/scan-parallelo.svg
:name: fig-scan-parallelo
:alt: Due schemi affiancati della stessa ricorrenza su dodici passi, con lo stesso asse verticale dei turni, numerati da 0 a 11. A sinistra, in fila: una scala di pallini pieni scende in diagonale, una posizione per turno, e per arrivare in fondo ne servono undici. A destra, a raddoppio: quattro righe di frecce in cui la distanza fra le posizioni composte raddoppia (1, 2, 4, 8), i pallini pieni passano da 2 a 4 a 8 a 12, e dopo il quarto turno tutte le righe sotto restano vuote perché non c'è più niente da fare.
:width: 90%

Le due strade per svolgere la stessa ricorrenza su dodici passi, confrontate
sulla stessa scala: in verticale i turni, in orizzontale le posizioni della
sequenza. A sinistra si procede in sequenza, con una composizione per turno, e
il risultato definitivo (il pallino pieno) avanza di una posizione alla volta:
servono undici turni. A destra si compongono le posizioni distanti prima 1, poi
2, poi 4, poi 8; poiché a ogni turno raddoppia il tratto di sequenza già
riassunto, dopo quattro turni ogni posizione ha il suo risultato. Le due strade
danno gli stessi numeri, ma con un lavoro diverso: a sinistra si contano undici
composizioni, a destra trentatré, in cambio di quattro turni invece di undici.
```

L'algoritmo da solo non basta: Mamba tiene conto anche del modo in cui una
scheda grafica conserva i dati, cioè della sua
{doc}`gerarchia di memoria </GPU/gerarchia-memoria>`. È questa la parte
«hardware-aware» del procedimento, quella attenta a come è fatta la scheda.

`````{tab} Elementare

Sulla lavagna ci sono mille numeri, e una classe deve sommarli. Se lavora un
ragazzo solo, parte dal primo numero e va avanti, con quasi mille addizioni una
dopo l'altra, e nessuno può aiutarlo, perché per fare ogni somma deve aspettare
il risultato di quella precedente.

La classe intera, invece, può lavorare insieme, e ogni ragazzo ha il suo
numero. Al primo giro ciascuno somma al proprio numero quello del compagno che
lo precede; al secondo aggiunge quello che sta due posti prima, al terzo quello
che sta quattro posti prima. In questo modo a ogni giro raddoppia il tratto di
lavagna che ciascuno ha già sommato. Dopo dieci giri si arriva in fondo, perché
raddoppiando dieci volte si supera mille. Le addizioni sono molte di più,
perché a ogni giro lavorano quasi tutti; a crollare è l'attesa, che da mille
passi consecutivi scende a dieci giri.

Nella catena dei passi di Mamba, al posto dei numeri, sulla lavagna ci sono
istruzioni, e ognuna dice due cose: «del totale che hai, tieni questa parte» e
«aggiungici questo». Due istruzioni consecutive si fondono in una sola, dello
stesso identico tipo. Eseguire «tieni metà e aggiungi 4» e poi «tieni un decimo
e aggiungi 1» equivale a eseguire in una volta sola «tieni un ventesimo e
aggiungi 1,4». Infatti metà di un decimo è un ventesimo, e del 4 aggiunto con
la prima istruzione sopravvive un decimo, cioè 0,4, che sommato a 1 dà 1,4.
Questo basta per lavorare a coppie come la classe: due istruzioni diventano una,
quella si fonde con la vicina, e dopo una decina di giri il calcolo è finito.

I ragazzi, però, hanno una libertà che le istruzioni non hanno. Nella somma
l'ordine non conta: 3 più 5 fa quanto 5 più 3. Le due istruzioni di prima, se
si scambiano, danno un altro risultato: partendo da zero, «tieni un decimo e
aggiungi 1» seguito da «tieni metà e aggiungi 4» porta a 4,5, e non a 1,4. Le
istruzioni si possono raggruppare come si vuole, ma non si possono mai
scambiare, perché il loro ordine è l'ordine delle parole nella frase. Inoltre
non serve solo il totale finale: serve la somma fino a ciascun numero della
lavagna, e la classe ottiene anche queste somme strada facendo, un giro dopo
l'altro.

Resta da decidere dove conservare i risultati intermedi, ed è lo stesso
problema di un contabile che deve tenere la somma corrente di una lunghissima
lista di movimenti. Sulla scrivania
ha un foglietto, piccolo ma a portata di mano, e in cantina ha un archivio,
enorme ma lontano, dove ogni discesa richiede tempo. Scendere in archivio a
ogni riga, per depositare il totale e poi riprenderlo, è il modo più lento. Il
modo più rapido è tenere la somma sul foglietto, aggiornarla un movimento dopo
l'altro senza mai alzarsi, e scendere in cantina una volta sola, alla fine.

Mamba fa lo stesso. Il foglietto veloce è la memoria interna della scheda
grafica e l'archivio lontano è la sua memoria principale. Il foglietto non va
confuso con il riassunto che il modello si fa del testo: è il posto in cui la
scheda svolge le sue operazioni. Mamba carica i parametri una volta, svolge
tutta la catena sul foglietto e riporta in archivio soltanto il risultato; i
totali intermedi, che sono migliaia e ingombranti, in cantina non scendono mai.

I totali intermedi servono di nuovo quando si correggono i parametri, nel
passaggio all'indietro dell'addestramento, la *backpropagation*. Il contabile,
che non li ha messi in archivio, allora li rifà: rifare una somma costa meno
che tenere in archivio migliaia di fogli.

`````

`````{tab} Superiore

L'operatore dello scan si scrive in una riga. Consideriamo una singola
componente dello stato, $h_t = a_t\,h_{t-1} + b_t$: nel caso diagonale $a_t$ e
$b_t$ sono le componenti corrispondenti di $\bar{\mathbf{A}}_t$ e di
$\bar{\mathbf{B}}_t x_t$, e sono quindi numeri. Ogni passo è allora la coppia
$(a_t, b_t)$, e la composizione di due passi dà

$$
(a_1, b_1) \bullet (a_2, b_2) = (a_2 a_1,\; a_2 b_1 + b_2),
$$

dove il fattore di sinistra è il passo che viene prima. La famiglia è dunque
chiusa, perché il risultato è ancora una coppia dello stesso tipo, e la
chiusura rende lo scan conveniente: ogni nodo dell'albero delle composizioni si
calcola con due moltiplicazioni e una somma. L'operatore è anche associativo,
perché lo è la composizione di funzioni, e questo permette di riassociare
l'albero a piacere. L'associatività, però, vale per qualunque ricorrenza, anche
non lineare; in quel caso la composta di due passi non ha una forma chiusa, e
riassociare non porta alcun vantaggio. L'operatore non è commutativo, e non
potrebbe esserlo, perché l'ordine dei fattori è l'ordine della sequenza.

Le versioni classiche dello scan sono due, e hanno la stessa profondità ma un
lavoro diverso. Sia $L$ la lunghezza della sequenza. La versione **a
raddoppio** compone a ogni turno le posizioni distanti prima 1, poi 2, poi 4:
raggiunge la profondità $O(\log L)$, ma con un lavoro $O(L\log L)$, cioè con
il lavoro della versione sequenziale moltiplicato per il numero dei turni. La
versione di
**Blelloch**, con una passata che sale lungo l'albero e una che scende, ha la
stessa profondità $O(\log L)$ e un lavoro $O(L)$, come la versione sequenziale.
In entrambe il numero di turni scende da $L$ al suo logaritmo, ed è il numero
di turni a determinare l'attesa.

Finora il lavoro è stato contato in composizioni. Per uno stato diagonale una
composizione costa $O(N)$, perché si combinano elemento per elemento le coppie
$(\mathbf{a}, \mathbf{b}) \in \mathbb{R}^N \times \mathbb{R}^N$; per una
$\mathbf{A}$ piena costa $O(N^3)$, perché richiede un prodotto di matrici. Per
questo S5 e Mamba adottano la transizione diagonale, con la quale il lavoro
totale è $O(LN)$ con Blelloch e $O(LN \log L)$ a raddoppio.

La versione a raddoppio è quella descritta da Hillis e Steele
{cite}`hillis1986data`, quella a due passate è di Blelloch
{cite}`blelloch1990prefix`. L'idea di applicarle alle ricorrenze lineari delle
reti neurali è di Martin e Cundy {cite}`martin2018parallelizing`, e da lì la
riprendono S5 e Mamba.

Quanto all'hardware, la GPU ha una memoria capiente ma lenta, la HBM, e una
memoria molto più piccola e veloce, la SRAM on-chip. Il collo di bottiglia di
una ricorrenza selettiva è lo stato espanso, che ha forma
$(\texttt{batch}, L, ED, N)$: le sue dimensioni sono, nell'ordine, il batch,
la lunghezza, i canali interni ($E$ volte la dimensione $D$ del modello) e la
dimensione dello stato.
Materializzarlo tutto in HBM sarebbe proibitivo, sia per la memoria occupata
sia per la banda.

Mamba lo evita con la **fusione dei kernel** (*kernel fusion*). Carica i
parametri $(\Delta, \mathbf{A}, \mathbf{B}, \mathbf{C})$ dalla HBM alla SRAM,
esegue *in* SRAM la discretizzazione e la ricorrenza tramite il parallel scan,
e riporta in HBM soltanto l'uscita $\mathbf{y}$, di dimensione
$(\texttt{batch}, L, ED)$. Lo stato espanso non viene mai scritto nella memoria
lenta: viene creato e consumato interamente in SRAM.

L'ingombro dello stato espanso si calcola facilmente. Prendiamo ad esempio
Mamba-130M, con $D = 768$, fattore di espansione $E = 2$ (quindi 1536 canali
interni) e $N = 16$, e consideriamo una sola sequenza e un solo strato:

```python
# lo stato espanso di uno strato di Mamba-130M: D = 768, E = 2, N = 16
canali, stato = 2 * 768, 16   # canali interni (E per D) e stato per canale
for lunghezza in (2048, 2**20):
    elementi = lunghezza * canali * stato
    print(f"L = {lunghezza:>7}: stato espanso {4 * elementi / 1e6:>7.0f} MB, "
          f"ingresso {4 * lunghezza * canali / 1e6:>5.0f} MB (float32)")
```

```text
L =    2048: stato espanso     201 MB, ingresso    13 MB (float32)
L = 1048576: stato espanso  103079 MB, ingresso  6442 MB (float32)
```

Lo stato espanso occupa $N = 16$ volte l'ingresso: duecento megabyte a 2048
token, più di cento gigabyte a un milione. Il numero di operazioni, invece, è
$O(LDN)$ per la ricorrenza e $O(LD \log L)$ per la convoluzione, per cui con
$N$ piccolo e sequenze lunghe la ricorrenza può richiederne perfino meno
{cite}`gu2023mamba`. Rinunciando alla convoluzione si perde la sua forma
parallela, sostituita dallo scan, ma non l'efficienza nel numero di operazioni.

Alla fusione dei kernel si aggiunge la **ricomputazione** (*recomputation*).
Nell'addestramento il passo all'indietro (*backward*) ha bisogno degli stati
intermedi $\mathbf{h}_t$ per calcolare i gradienti, e salvarli tutti
occuperebbe tanta memoria quanta ne occupa lo stato espanso materializzato.
Mamba quindi non li salva, ma li ricalcola durante il backward, rifacendo la
ricorrenza. È lo stesso compromesso di
{doc}`FlashAttention </GPU/flash-attention>` e del *gradient checkpointing*: si
esegue un po’ di calcolo in più per risparmiare molta memoria. In questo modo
il selective scan ha lo stesso profilo di memoria di un'implementazione
ottimizzata dell'attenzione, senza mai occupare la HBM con lo stato espanso.

`````

La funzione `ssm_selettivo` calcola la ricorrenza selettiva di un canale con un
ciclo sulla posizione $t$:
$\mathbf{h}_t = \bar{\mathbf{A}}_t\,\mathbf{h}_{t-1} + \bar{\mathbf{B}}_t\,x_t$
e $y_t = \mathbf{C}_t^{\top}\mathbf{h}_t$. Lo stesso $\mathbf{y}$ si calcola
poi in due modi senza il ciclo, e i risultati si confrontano.

```python
import torch

# SSM selettivo, un canale: stato h di dimensione N.
# I parametri B, C, delta dipendono dal token (indice t); A e' fisso.
def ssm_selettivo(x, A, B, C, delta):
    # x: (L,)   input del canale
    # A: (N,)   diagonale fissa (valori negativi, per stabilita')
    # B, C: (L, N)  generati da x, cambiano a ogni passo
    # delta: (L,)   passo di discretizzazione, generato da x
    L, N = B.shape
    h = torch.zeros(N, dtype=x.dtype, device=x.device)
    y = torch.empty_like(x)
    for t in range(L):
        A_bar = torch.exp(delta[t] * A)   # A-bar_t = exp(delta_t A), diagonale
        B_bar = delta[t] * B[t]           # discretizzazione semplificata di B
        h = A_bar * h + B_bar * x[t]      # h_t = A-bar_t h_{t-1} + B-bar_t x_t
        y[t] = torch.dot(C[t], h)         # y_t = C_t . h_t
    return y
```

Il ciclo `for` è la forma ricorrente, quella usata in inferenza: un
aggiornamento dopo l'altro, con costo e memoria costanti per token.

Il primo dei due modi senza ciclo è la forma convoluzionale di S4: se le regole
non cambiano da un passo all'altro, lo stesso risultato si ottiene con un filtro
unico che scorre sulla sequenza. Congeliamo quindi i tre parametri che
dipendevano dal token ($\mathbf{B}_t$, $\mathbf{C}_t$ e $\Delta_t$),
costruiamo quel filtro e
confrontiamo il risultato con quello del ciclo.

```python
torch.manual_seed(0)
L, N = 12, 4
x = torch.randn(L, dtype=torch.float64)
A = -torch.rand(N, dtype=torch.float64) - 0.5      # autovalori negativi
B_fisso = torch.randn(N, dtype=torch.float64)
C_fisso = torch.randn(N, dtype=torch.float64)
delta = torch.full((L,), 0.4, dtype=torch.float64)

# stessi parametri a ogni passo: il sistema e' invariante nel tempo (LTI)
y_ric = ssm_selettivo(x, A, B_fisso.repeat(L, 1), C_fisso.repeat(L, 1), delta)

# il kernel K_j = C A-bar^j B-bar: quanto pesa ancora un ingresso di j passi fa
A_bar = torch.exp(0.4 * A)
B_bar = 0.4 * B_fisso
K = torch.stack([(C_fisso * A_bar**j * B_bar).sum() for j in range(L)])

# la convoluzione causale con quel kernel, scritta a mano
y_conv = torch.stack([(K[: t + 1] * torch.flip(x[: t + 1], (0,))).sum()
                      for t in range(L)])

print("ricorrenza vs convoluzione, scarto massimo sotto 1e-12:",
      (y_ric - y_conv).abs().max().item() < 1e-12)
```

```text
ricorrenza vs convoluzione, scarto massimo sotto 1e-12: True
```

Il secondo modo è il *parallel scan*. Anche quando le regole cambiano a ogni
passo e il filtro unico non esiste più, lo scan calcola lo stesso vettore `y`
del ciclo, raggruppando i passi invece di percorrerli uno dopo l'altro.

```python
def scan_parallelo(a, b):
    """Ricorrenza h_t = a_t h_{t-1} + b_t svolta a raddoppio.

    Ogni passo e' la coppia (a_t, b_t), e comporne due da'
    (a1, b1) . (a2, b2) = (a2 a1, a2 b1 + b2): ancora una coppia (la
    famiglia e' chiusa), e l'operazione e' associativa, quindi i passi si
    possono fondere e raggruppare a piacere.
    """
    a, b = a.clone(), b.clone()
    salto = 1
    while salto < a.shape[0]:
        a_prec, b_prec = a[:-salto].clone(), b[:-salto].clone()
        b[salto:] = a[salto:] * b_prec + b[salto:]
        a[salto:] = a[salto:] * a_prec
        salto *= 2          # 1, 2, 4, 8, ...: log L iterazioni invece di L
    return b                # b_t contiene ora h_t

# parametri che cambiano a ogni passo: il sistema e' selettivo
B = torch.randn(L, N, dtype=torch.float64)
C = torch.randn(L, N, dtype=torch.float64)
delta = torch.rand(L, dtype=torch.float64) * 0.5 + 0.1
y_ciclo = ssm_selettivo(x, A, B, C, delta)

A_bar = torch.exp(delta[:, None] * A)          # (L, N)
B_bar = delta[:, None] * B * x[:, None]        # (L, N)
H = scan_parallelo(A_bar, B_bar)               # tutti gli stati in una volta
y_scan = (C * H).sum(dim=1)

print("ciclo vs scan parallelo, scarto massimo sotto 1e-12:",
      (y_ciclo - y_scan).abs().max().item() < 1e-12)
```

```text
ciclo vs scan parallelo, scarto massimo sotto 1e-12: True
```

In tutti e due i confronti lo scarto resta al livello degli arrotondamenti
della doppia precisione, ben sotto $10^{-12}$: le forme messe a confronto
calcolano quindi la stessa funzione. Ritorna così la doppia natura che accomuna
tutta questa famiglia di modelli, con una forma parallela per addestrare in
fretta e una forma ricorrente a costo costante per generare.

## Il blocco Mamba

Il nucleo selettivo è racchiuso nel **blocco Mamba**, che nasce dalla fusione
di due componenti già noti. Il primo è il blocco H3 {cite}`fu2023h3`, che aveva
adattato gli SSM al linguaggio mettendo attorno al nucleo ricorrente un
cancello d'uscita. Il cancello è formato da due rami che si moltiplicano
elemento per elemento, e uno dei due regola quanto dell'altro passa: è lo
stesso schema del gate d'uscita della cella mLSTM, descritta nella
{doc}`sezione sulle architetture
lineari </AttenzioneLineare/architetture-lineari>`. Il secondo componente è il
*gated MLP*, la variante con cancello dello strato che nei Transformer segue
l'attenzione.

Il cancello del blocco agisce posizione per posizione, mentre [la selezione, che
agisce lungo la sequenza, sta dentro l'SSM, in $\Delta_t$, $\mathbf{B}_t$ e
$\mathbf{C}_t$]{.pt-matita}. La rete è formata da questo solo tipo di blocco,
ripetuto decine di volte con una normalizzazione e una connessione residua; i
Transformer, invece, alternano attenzione e MLP.

```{figure} ../figures/blocco-mamba.svg
:name: fig-blocco-mamba
:alt: Diagramma del blocco Mamba. Dal basso, l'ingresso si divide in due rami dopo una proiezione lineare. Il ramo principale attraversa in sequenza una convoluzione causale monodimensionale (Conv1d), un'attivazione SiLU e l'SSM selettivo (S6). Il ramo parallelo attraversa una sola attivazione SiLU. I due rami si incontrano in un gating moltiplicativo, il cui risultato passa per una proiezione lineare di uscita. Un tratteggio scavalca l'intero blocco e si richiude su un simbolo di somma: è la connessione residua.
:width: 85%

Il blocco Mamba, che si ripete identico decine di volte. Dopo una proiezione
lineare l'ingresso si divide in due rami: quello principale (a sinistra) passa
per una convoluzione causale corta (Conv1D), una SiLU e l'SSM selettivo; quello
parallelo (a destra) passa per una sola SiLU e fa da cancello. I due rami si
moltiplicano elemento per elemento ($\odot$), e una proiezione di uscita riporta
il risultato alla dimensione di partenza. Il tratteggio è la connessione
residua: l'ingresso del blocco, che il disegno chiama $x$, viene sommato
($\oplus$) alla sua uscita.
```

Seguiamo il percorso della {numref}`fig-blocco-mamba` dal basso verso l'alto.

`````{tab} Elementare

Il blocco è una piccola catena di montaggio. Il pezzo grezzo, cioè il token,
entra e viene subito sdoppiato in due copie che seguono percorsi diversi. La
copia principale passa per tre stazioni. La prima guarda i quattro pezzi
appena passati, mai quelli che devono ancora arrivare: è una convoluzione
corta, una piccola finestra che non ha niente a che vedere con il filtro lungo
quanto il testo a cui Mamba ha rinunciato. Poi la copia passa per un
ammorbidimento
(l'attivazione), e infine per il nucleo selettivo, che decide che cosa
ricordare del lungo passato. La seconda copia prende una scorciatoia con un
solo ammorbidimento e diventa un cancello. Alla fine i due rami si incontrano di
nuovo, e il cancello, moltiplicandosi con il ramo principale, regola quanto di
esso lasciar passare.

Un'ultima proiezione riporta il pezzo alla forma di partenza, e a esso si somma
il pezzo originale, portato in cima da un passaggio separato: in questo modo le
lavorazioni aggiungono qualcosa al pezzo invece di sostituirlo. La rete intera
ripete questa stessa catena decine di volte, una sopra l'altra, senza
attenzione e senza strati di altro tipo.

`````

`````{tab} Superiore

Sia $\mathbf{u} \in \mathbb{R}^{D}$ l'attivazione in ingresso al blocco. Il
flusso è il seguente:

1. **Proiezione in ingresso**: una proiezione lineare porta $\mathbf{u}$ alla
   dimensione $2ED$, con fattore di espansione $E = 2$, e il risultato si
   divide in due rami da $ED$ canali: il ramo principale e il ramo di *gating*
   $\mathbf{z}$.
2. **Convoluzione causale 1D**: una `Conv1d` *depthwise*, con un filtro per
   canale e una finestra di 4 passi, scorre sul ramo principale lungo la
   dimensione temporale. È «causale» perché ogni posizione vede solo il proprio
   passato immediato, senza alcuna fuga di informazione dal futuro. È la stessa
   idea del filtro che scorre già vista nelle reti convoluzionali, ridotta a
   una dimensione e a pochi passi, e fornisce un contesto locale a basso costo
   prima dell'SSM.
3. **Attivazione SiLU**: si applica $\mathrm{SiLU}(x) = x\,\sigma(x)$, dove
   $\sigma$ è la sigmoide. La SiLU, nota anche come *Swish*, è una variante
   liscia della ReLU delle {doc}`funzioni di
   attivazione </RetiNeurali/funzioni-attivazione>`. Il risultato è l'ingresso
   $\mathbf{x}_t$ dell'SSM, da cui si ricavano $\mathbf{B}_t$, $\mathbf{C}_t$ e
   $\Delta_t$.
4. **SSM selettivo (S6)**: il ramo attraversa il nucleo selettivo, con uno
   stato di dimensione $N = 16$ per canale, con
   $\mathbf{B}_t, \mathbf{C}_t, \Delta_t$ generati dall'ingresso e con il
   calcolo affidato al parallel scan.
5. **Gating moltiplicativo**: l'uscita dell'SSM viene moltiplicata elemento
   per elemento per il ramo parallelo passato per la SiLU,
   $\mathbf{y} \odot \mathrm{SiLU}(\mathbf{z})$. Questo prodotto fa da
   cancello (*gate*): regola, canale per canale, quanto dell'uscita ricorrente
   lasciar passare.
6. **Proiezione in uscita**: una proiezione lineare riporta il risultato alla
   dimensione del modello.

Come in un Transformer, il blocco è racchiuso fra una normalizzazione
(LayerNorm o RMSNorm) e una connessione residua, e si impila sempre identico,
senza alternare attenzione e *feed-forward*. Quasi tutti i parametri si trovano
nelle proiezioni, $3ED^2$ per blocco ($2ED^2$ in ingresso, $ED^2$ in uscita),
e due blocchi Mamba hanno quindi tanti parametri quanti i $12D^2$ di uno strato
di Transformer con attenzione e MLP {cite}`gu2023mamba`.

`````

## Cosa ottiene Mamba

Messi insieme questi componenti (la scelta di che cosa ricordare, il modo di
eseguirla in fretta sulla scheda grafica e il blocco che li contiene), che cosa
si ottiene?

`````{tab} Elementare

Si ottengono soprattutto due cose. La prima è un costo lineare: con un testo
doppio il lavoro è doppio. Il vantaggio si sente nella generazione parola per
parola, perché a ogni parola nuova il modello non deve rileggere il testo già
scritto: gli basta il suo riassunto, che ha sempre la stessa dimensione.

La seconda è la portata, cioè la lunghezza delle sequenze che il modello
riesce a gestire, ma conta dove è stata misurata: le sequenze da un milione di
passi, su cui Mamba continua a migliorare, non sono testo. Sono
suono grezzo, dove un passo è un campione sonoro (in un secondo di
registrazione ce ne sono circa sedicimila, quindi un milione di campioni è poco
più di un minuto), e sequenze di DNA, dove un passo è una lettera del genoma.
Sul linguaggio i contesti provati nell'articolo restano molto più corti,
dell'ordine delle migliaia di parole. [Che lo stesso metodo funzioni su tre
materiali così diversi indica comunque che il meccanismo non ha niente di
specificamente linguistico]{.pt-matita}.

Gli autori hanno anche misurato quale delle tre cose regolate dal buttafuori
conti di più. Presa da sola, la scelta del tempo da dedicare a ciascuno conta
più di ognuna delle altre due, e tutte e tre insieme danno il risultato
migliore. Una memoria più capiente, infine, serve solo a chi sceglie: data
a un tornello, non cambia niente.

`````

`````{tab} Superiore

Il bilancio, limitato ai meccanismi, è il seguente:

- Tempo lineare nella lunghezza della sequenza, contro il tempo quadratico
  dell'attenzione piena.
- Inferenza a memoria costante: lo stato ricorrente prende il posto della
  KV cache, che in un Transformer cresce con il contesto e va
  riletta a ogni token generato. Da qui deriva il vantaggio di throughput in
  generazione.
- Scaling verificato fino a sequenze dell'ordine di $10^6$ passi, lunghezze
  alle quali l'attenzione piena non è praticabile. Le misure a quella lunghezza
  riguardano l'audio grezzo e la genomica; sul linguaggio i contesti
  dell'articolo restano di qualche migliaio di token.
- Quali parametri contano: se è selettivo il solo $\Delta$, la perplessità
  passa da 10,93 a 9,81; se lo è il solo $\mathbf{B}$, passa a 10,15; se lo è
  il solo $\mathbf{C}$, a 9,98; se lo sono tutti e tre, a 8,71 (tabella 7
  dell'articolo).
- Perché uno stato grande conviene solo con la selezione: portare $N$ da 1 a
  16 migliora la perplessità di circa un punto (da 9,73 a 8,71) con poco più
  dell’1% di parametri in più, ma solo se $\mathbf{B}$ e $\mathbf{C}$ sono
  selettivi; con $\mathbf{B}$ e $\mathbf{C}$ costanti la perplessità resta
  ferma intorno a 9,8 (tabella 10). È questo risultato a rendere
  interessante lo stato molto più grande di Mamba-2.
- [Il meccanismo non è specifico del testo: gli stessi blocchi si addestrano
  su audio e su DNA]{.pt-matita}. Il DNA è una sequenza di simboli discreti
  (le quattro basi), senza un lessico di parole e con dipendenze lunghissime;
  l'audio è un segnale continuo campionato, nell'articolo a sedicimila valori
  al secondo.

`````

Restano due limiti. Il primo è che lo *scan* selettivo non usa i *tensor core*
della GPU, le unità progettate per le moltiplicazioni di matrici, nelle quali si
concentra quasi tutta la potenza di calcolo della scheda. Il secondo è che lo
stato di dimensione fissa, che rende Mamba efficiente, diventa un ostacolo
quando serve ritrovare un dettaglio preciso in un contesto molto lungo. Mamba-2
risolve il primo, riscrivendo lo scan come una moltiplicazione di matrici, e
attenua soltanto il secondo: con i tensor core uno stato più grande costa poco,
ma nessuno stato di dimensione fissa elimina il limite, come spiega
{doc}`Panorama e limiti </StateSpaceModel/panorama-e-limiti>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- S4 tratta ogni parola con la stessa regola, come un tornello: ha una memoria
  lunga, ma non sa scegliere. Mamba {cite}`gu2023mamba` mette al suo posto un
  buttafuori, che guarda in faccia chi passa e decide sul momento quanto
  scriverne nel riassunto e quanto lasciar cadere. Questa capacità di scegliere
  è la selettività.
- La scelta ha una conseguenza: se la regola cambia a ogni parola, non esiste
  più un filtro unico, e non si può più calcolare tutta la sequenza in una volta
  sola. Resta la ricorrenza, che va resa parallela in un altro modo.
- La velocità si recupera con lo scan: due passi si fondono in un passo dello
  stesso tipo, e la catena si svolge a gruppi (a coppie, poi a quattro, poi a
  otto) invece che uno dopo l'altro. Le operazioni aumentano, ma i turni di
  attesa crollano. Inoltre Mamba tiene il lavoro nella memoria piccola e vicina
  della scheda grafica, come il contabile che non scende in cantina a ogni riga,
  e rifà i risultati intermedi che gli serviranno dopo invece di conservarli.
- Il blocco Mamba è una piccola catena di montaggio, ripetuta decine di volte.
  Il pezzo si sdoppia: una copia passa per la lavorazione lunga (uno sguardo ai
  pezzi appena passati, mai a quelli che devono ancora arrivare; un
  ammorbidimento; il nucleo selettivo), l'altra fa da cancello, e alla fine le
  due copie si moltiplicano. Non ci sono l'attenzione né altri tipi di blocco.
- Che cosa se ne ricava: il lavoro cresce in proporzione alla lunghezza (con un
  testo doppio il lavoro è doppio, non quadruplo), la memoria durante la
  generazione non cresce mai, e si gestiscono sequenze dell'ordine del milione
  di passi, misurate però fuori dal linguaggio (un minuto di suono grezzo, un
  tratto di genoma). Restano due limiti: lo scan non usa le parti più veloci
  della scheda grafica (lo risolverà Mamba-2), e una memoria di dimensione fissa
  fatica a ricordare parola per parola (Mamba-2 lo attenua soltanto).
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- S4 è invariante nel tempo (LTI): usa gli stessi parametri a ogni passo, e ha
  quindi un kernel di convoluzione fisso, ma nessuna capacità di scegliere in
  base al contenuto. Mamba {cite}`gu2023mamba` rende l'SSM selettivo (S6).
- Con la selettività $\mathbf{B}_t, \mathbf{C}_t, \Delta_t$ diventano funzioni
  dell'ingresso. La matrice $\mathbf{A}$ resta fissa, ma poiché
  $\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A})$ e $\Delta_t$ dipende da
  $\mathbf{x}_t$, anche la transizione dipende di fatto dai dati. Si perde
  così l'invarianza nel tempo: la convoluzione non è più disponibile, e serve
  uno scan.
- Il vantaggio è il ragionamento basato sul contenuto (*selective copying*,
  *induction heads*), che un SSM LTI non sa svolgere: sul selective copying il
  nucleo S4 si ferma al 18%, quello selettivo arriva al 97%. Nel caso scalare
  la ricorrenza selettiva è una cella a cancello (Teorema 1 dell'articolo): è
  lo stesso passaggio che le attenzioni lineari compiono con i gate dipendenti
  dai dati, raggiunto dal versante dei sistemi dinamici.
- La composizione di due passi della ricorrenza è un passo dello stesso tipo
  (la famiglia è chiusa), e la composizione è associativa. Ne deriva il
  parallel scan, con profondità $O(\log L)$ e lavoro $O(L)$ nella versione di
  Blelloch ($O(L\log L)$ in quella a raddoppio), eseguito su unità generiche e
  non sui tensor core. Le ottimizzazioni hardware-aware (*kernel fusion* in
  SRAM e ricomputazione nel backward) evitano di materializzare lo stato
  espanso in HBM.
- Il blocco Mamba fonde il blocco H3 {cite}`fu2023h3` con un *gated MLP*
  ($E=2$): proiezione in ingresso → Conv1d causale → SiLU → SSM selettivo →
  gating moltiplicativo con ramo parallelo (SiLU) → proiezione in uscita, con
  normalizzazione e connessioni residue. La rete usa un solo tipo di blocco,
  senza attenzione né MLP separati.
- Che cosa ottiene: tempo lineare nella lunghezza, inferenza a memoria costante
  (nessuna KV cache che cresce), scaling verificato fino a
  $\sim 10^6$ passi su audio grezzo e genomica (sul linguaggio, contesti molto
  più corti), e lo stesso impianto valido per tutte e tre le modalità. Restano
  aperti due limiti che Mamba-2 affronterà: lo scan non usa i tensor core, e lo
  stato di dimensione fissa limita il recall esatto.
```

`````
