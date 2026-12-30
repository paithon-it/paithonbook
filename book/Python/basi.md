---
titolo_ricerca: "Python per l'AI: variabili, strutture dati e funzioni"
descrizione: "Le basi di Python che servono al machine learning: tipi e
  variabili, liste e dizionari, controllo di flusso, funzioni e list
  comprehension."
---
# Le basi di Python

Il nucleo di Python è piccolo. Nelle versioni attuali il linguaggio riserva a
sé 35 termini, come `if`, `for` e `def`, che per questo non si possono usare
come nomi e si chiamano **parole chiave** (*keywords*). A questi si aggiungono
pochi costrutti, che valgono in casi diversi e si combinano fra loro: con la
stessa forma, ad esempio, un `for` ripete un'operazione per ogni numero di una
lista o per ogni lettera di una parola, senza una regola speciale per ciascun
caso.

Partiamo dagli elementi di base del linguaggio e passiamo poi agli strumenti
che si incontrano appena si legge codice scritto da altri: le comprehension, i
messaggi d'errore, le classi, i decoratori e il modo in cui Python esegue più
compiti nello stesso momento.

## Tipi fondamentali e variabili

Il primo passo, in un programma, è dare un nome a un valore, per poterlo usare
di nuovo più avanti; quel nome si chiama **variabile**. In Python la crei con
il segno `=`, che qui non significa «è uguale a», come in matematica, ma
«associa il nome a sinistra al valore a destra», come un'etichetta attaccata a
un oggetto. Ad esempio, `eta = 34` si legge «da adesso `eta` vale 34». Per
*chiedere* se due valori sono uguali serve invece il doppio uguale, `==`.

Ogni valore appartiene a una categoria, detta **tipo**: un numero, un testo, un
valore vero o falso, una lista di altri valori. Non devi dichiarare il tipo, ed
è una comodità: Python lo riconosce da sé guardando il valore. Tre tipi si
incontrano più spesso degli altri: il numero singolo, la **stringa** (una
sequenza di caratteri, cioè un testo) e la **lista** (una sequenza di valori,
ciascuno al suo posto: primo, secondo, terzo).

```{figure} ../figures/numeri-stringhe-liste.svg
:name: fig-tre-contenitori
:alt: "Tre rappresentazioni affiancate: il numero come una scatolina sigillata che contiene un solo valore; la stringa come una catena di caselle, una per carattere, che si possono leggere ma non riscrivere; la lista come una fila di caselle numerate a partire da zero, che si possono sia leggere sia sostituire."
:width: 96%

Tre forme di contenitore, che si distinguono per la possibilità di cambiarne il
contenuto: la lista si può modificare, la stringa no.
```

Si noti che nel disegno le caselle della lista sono numerate a partire da zero:
la prima è la numero 0, la seconda la numero 1. La convenzione sembra strana,
ma ha una ragione precisa: il numero di una casella dice *quanti passi fare
dall'inizio* per arrivarci, e la prima si raggiunge senza fare nessun passo.

La distinzione mostrata in {numref}`fig-tre-contenitori` si chiama
**mutabilità** ed è all'origine di molti errori di chi comincia. Una stringa
non si può modificare: da `"casa"` si ottiene `"Casa"` solo costruendo una
stringa nuova, e quella vecchia resta intatta. Una lista, invece, si modifica
sul posto: in `[3, 1, 4]` si può mettere un 5 dove c'è il 4, e la lista resta la
stessa. Ne segue che, se affidi un valore a una funzione (un gruppo di
istruzioni a cui si è dato un nome), [la funzione può modificare la lista che le
passi, ma non la stringa]{.pt-matita}.

```python
eta = 34             # int   -> un numero intero
temperatura = 36.6   # float -> un numero con la virgola
nome = "Ada"         # str   -> una stringa di testo
attiva = True        # bool  -> vero (True) o falso (False)
```

Sono i quattro tipi di base: gli interi (`int`), i decimali (`float`), le
stringhe (`str`) e i booleani (`bool`), che hanno due soli valori, `True` e
`False`. Nel codice i decimali si scrivono con il punto, all'inglese, come in
`36.6`.

Per sapere di che tipo è un valore basta chiamare `type`. **Chiamare** uno
strumento del genere vuol dire scriverne il nome e mettere fra parentesi il
valore su cui deve lavorare, per ottenere in risposta un risultato. Gli
strumenti che si usano in questo modo prendono il nome di **funzioni**.

```python
type(temperatura)    # -> <class 'float'>
type(nome)           # -> <class 'str'>
```

La risposta nomina una *classe*, che è il nome tecnico del tipo di un valore:
`float` è la classe di tutti i numeri con la virgola. Che cosa sia una classe in
generale, e come se ne costruisce una propria, lo spiega il paragrafo «Un
assaggio di oggetti: le classi»; per ora la risposta si legge «è un `float`».

Nei programmi capita di continuo di comporre una stringa a partire da altri
valori, e per farlo ci sono le **f-string**. Se metti una `f` prima delle
virgolette, puoi inserire il valore di una variabile direttamente nel testo,
scrivendone il nome fra parentesi graffe, invece di concatenare più pezzi.

```python
nome, eta = "Ada", 36            # due nomi a sinistra, due valori a destra:
                                 # nome <- "Ada", eta <- 36, in ordine
f"{nome} ha {eta} anni"          # -> 'Ada ha 36 anni'
f"la metà di {eta} è {eta / 2}"  # -> 'la metà di 36 è 18.0'
```

Il risultato è `18.0` e non `18` perché in Python 3 la divisione con la barra
`/` restituisce sempre un numero con la virgola, anche quando il risultato è
intero. Per il quoziente intero, cioè il risultato della divisione senza il
resto, si usa la doppia barra: `36 // 2` dà `18`, e `7 // 2` dà `3`.

Dentro le graffe può stare qualsiasi **espressione**, cioè qualunque scrittura
che Python sappia ridurre a un valore: un calcolo, il nome di una variabile,
una chiamata a una funzione. Dopo l'espressione si possono aggiungere i due
punti e una **specifica di formato**, che può indicare, fra l'altro, quante
cifre mostrare dopo la virgola e in quale forma. In `.3f`, ad esempio, `.3`
chiede tre cifre dopo la virgola e `f` un decimale in notazione ordinaria; in
`.1%` la cifra è una sola, e `%` chiede una percentuale, cioè moltiplica il
valore per cento e aggiunge il segno di percentuale. La specifica serve ogni
volta che si vuole leggere un numero senza le cifre in eccesso che il computer
calcola:

```python
loss = 0.0347218                 # l'errore di un modello: troppe cifre da leggere
f"loss: {loss:.3f}"              # -> 'loss: 0.035'      tre cifre, da decimale
f"accuratezza: {0.8723:.1%}"     # -> 'accuratezza: 87.2%'  una cifra, in percento
```

`````{tab} Elementare

Una variabile è un’etichetta adesiva attaccata a un valore. `nome = "Ada"` vuol
dire "d'ora in poi l'etichetta `nome` sta su questa stringa". Puoi staccare
l'etichetta e attaccarla a un altro valore quando vuoi, anche a un valore di
tipo diverso:

```python
x = 5          # x è appiccicata a un intero
x = "cinque"   # ora la stessa etichetta sta su una stringa
```

Il tipo, infatti, è del valore e non dell'etichetta. Questo modo di fare si
chiama **tipizzazione dinamica** (*dynamic typing*), ed è una delle ragioni per
cui il codice Python si scrive in fretta.

Niente impedisce di mettere due etichette sullo stesso valore. Scrivendo `b = a`
attacchi il secondo nome allo stesso valore a cui è attaccato il primo, senza
crearne uno nuovo. Con i numeri questo non fa differenza, ma con una lista sì,
perché la lista si modifica sul posto.

Se `a` è `[1, 2]` e dopo `b = a` scrivi `b.append(3)`, che aggiunge un elemento
in fondo alla lista, adesso anche `a` vale `[1, 2, 3]`. La lista, infatti, è
una sola, con due etichette attaccate sopra, e chi la guarda attraverso `a`
vede la modifica fatta attraverso `b`.

Se volevi una lista a parte, la copia va chiesta esplicitamente:
`b = a.copy()` costruisce una seconda lista con dentro gli stessi valori, e da
quel momento le due liste sono indipendenti. La {numref}`fig-due-nomi-una-lista`
mette a confronto i due casi.

```{figure} ../figures/due-nomi-una-lista.svg
:name: fig-due-nomi-una-lista
:alt: "Due casi a confronto, uno sopra l'altro. In alto, dopo b = a e b.append(3), le etichette a e b indicano la stessa lista, che contiene 1, 2 e 3. In basso, dopo b = a.copy() e b.append(3), le liste sono due: a indica la lista con 1 e 2, b indica la lista con 1, 2 e 3."
:width: 80%

La stessa aggiunta, `b.append(3)`, dopo `b = a` e dopo `b = a.copy()`. Nel primo
caso la lista è una sola e il 3 si vede anche attraverso `a`; nel secondo le
liste sono due, e `a` resta `[1, 2]`.
```

`````

`````{tab} Superiore

Python è **dinamicamente tipizzato** (*dynamically typed*): il tipo appartiene
all’*oggetto* e non al nome. Un nome è solo un riferimento, e l'istruzione
`x = 5` lega il nome `x` all'oggetto intero `5`. Ogni valore è un oggetto con
un tipo determinato a runtime, e lo stesso nome può essere riassegnato a
oggetti di tipo diverso in momenti diversi.

La tipizzazione dinamica, però, non implica una tipizzazione debole: fra tipi
incompatibili Python non esegue conversioni implicite, e ad esempio `"1" + 1`
solleva `TypeError` invece di produrre `"11"` o `2`.

Gli `int` hanno precisione arbitraria, per cui non esiste overflow a 64 bit. I
`float` sono numeri in virgola mobile IEEE 754 a 64 bit (*double*), con una
quindicina di cifre decimali significative. Un decimale come $0{,}1$ non è
rappresentabile esattamente (`0.1 + 0.2 == 0.3` è `False`), e due `float` si
confrontano quindi con `math.isclose`. Le `str` sono sequenze Unicode
immutabili; `bool` è una sottoclasse di `int`, e infatti `True == 1` e
`False == 0`.

Dal fatto che il tipo appartiene all'oggetto discende lo stile detto **duck
typing**: conta che cosa un oggetto *sa fare*, non a quale classe appartiene. Ad
esempio, `len(x)` accetta qualunque oggetto la cui classe definisca il metodo
`__len__`.

Il modello a riferimenti ha due conseguenze immediate. La prima è l’**alias**:
`b = a` non copia nulla, ma dà un secondo nome allo stesso oggetto, per cui la
modifica `b.append(3)` è visibile anche attraverso `a`. Per ottenere una copia
servono `a.copy()`, che è superficiale (la lista è nuova, gli oggetti che
contiene sono gli stessi), oppure `copy.deepcopy`, che copia anche quelli.

La seconda è la distinzione fra due confronti: `is` chiede «sono lo stesso
oggetto?», `==` chiede «hanno lo stesso valore?». Sui numeri `is` dà risultati
che dipendono da come CPython riusa gli oggetti:
`x = 100000; y = 100000; x is y` risponde `True` se le due assegnazioni stanno
nello stesso blocco compilato, e `False` se le si digita separatamente
all'interprete. Per questo nei confronti fra numeri `is` non va usato, e il suo
unico uso da tenere a memoria è `if x is None`, dove `None` è l'oggetto con cui
Python indica l'assenza di un valore.

`````

## Le strutture dati di ogni giorno

Quattro contenitori bastano per quasi tutto il lavoro di ogni giorno: la lista,
la **tupla**, il **dizionario** e l’**insieme**. Nel codice si scrivono con i
nomi inglesi (`list`, `tuple`, `dict`, `set`), e ciascuno si riconosce dalle
parentesi che usa. Dizionario e insieme usano entrambi le graffe, e si
distinguono per i due punti che, nel dizionario, separano la chiave dal valore:

```python
numeri = [3, 1, 4, 1, 5]                 # list: ordinata, modificabile
punto  = (45.46, 9.19)                   # tuple: ordinata, immutabile
prezzi = {"pane": 1.2, "latte": 0.9}     # dict: coppie chiave: valore
unici  = {3, 1, 4, 1}                    # set: il secondo 1 sparisce da solo
```

Nel dizionario ogni valore si trova attraverso la sua **chiave**, cioè
quello che è scritto prima dei due punti, e la posizione non conta: ad esempio,
`prezzi["latte"]` dà `0.9`.

Nel set i valori scritti sono quattro, ma quelli che restano sono tre. Inserire
due volte lo stesso elemento non produce un errore, semplicemente non aggiunge
niente, e per questo `len(unici)`, che conta gli elementi, risponde `3`. Il set
serve a eliminare i doppioni e a verificare rapidamente se un elemento è
presente.

```{figure} ../figures/strutture-dati-python.svg
:name: fig-strutture-dati
:alt: Quattro schede a confronto (list ordinata e modificabile, tuple ordinata e immutabile, dict con coppie chiave-valore, set senza duplicati).
:width: 90%

Messe una accanto all'altra, le strutture si riconoscono a colpo d'occhio: le
parentesi quadre della lista, le tonde della tupla, le coppie del dizionario e
il set, in cui i doppioni si fondono da soli.
```

Per scegliere fra i quattro contenitori bastano poche domande: gli elementi
devono poter cambiare dopo la creazione? Si cercano per posizione, per chiave,
o basta sapere se ci sono? Possono ripetersi?

```{figure} ../figures/tuple-dizionari-set.svg
:name: fig-scelta-contenitore
:alt: "Tabella decisionale con una riga per contenitore, lista, tupla, dizionario e set, e quattro colonne: se mantiene l'ordine, se si può modificare dopo la creazione, se ammette duplicati, e infine la domanda guida che porta a sceglierlo. Una nota in calce ricorda che il dizionario conserva l'ordine di inserimento delle chiavi da Python 3.7."
:width: 96%

Le quattro righe rispondono a queste domande, e l'ultima colonna indica, per
ciascun contenitore, la domanda che porta a sceglierlo.
```

Nella {numref}`fig-scelta-contenitore` la colonna che decide più spesso è
quella della mutabilità. È anche la colonna che spiega a che cosa serve una
tupla, che a prima vista sembra soltanto una lista con qualcosa in meno.

Il primo vantaggio della tupla è che nessuna parte del programma può
sostituirne un elemento. Se scrivi le coordinate di Milano in una tupla, ad
esempio, quelle coordinate restano fisse. Se però un elemento è a sua volta una
lista, il contenuto di quella lista può cambiare: nella tupla `([1, 2], 3)` il
primo elemento può diventare `[1, 2, 9]`, ma non si può mettere un'altra lista
al suo posto.

Il secondo vantaggio è che una tupla può fare da chiave di un dizionario, mentre
una lista no. Il dizionario, infatti, calcola dove conservare ogni valore a
partire dal contenuto della chiave: è una **tabella hash** (*hash table*). Se la
chiave cambiasse dopo l'inserimento, il valore resterebbe nel posto calcolato
dal contenuto vecchio, dove nessuno lo cercherebbe più. [Come chiave va quindi
bene solo un valore che non cambia, nemmeno nelle sue parti
interne]{.pt-matita}. Una tupla di numeri va bene, una tupla che contiene una
lista no. Una coppia di città, ad esempio, è una chiave comoda per ritrovare la
distanza fra l'una e l'altra, qui in chilometri:

```python
distanze = {("Milano", "Roma"): 573, ("Milano", "Napoli"): 770}
distanze[("Milano", "Roma")]     # -> 573
```

`````{tab} Elementare

Ogni struttura ha un corrispettivo nella vita di tutti i giorni
({numref}`fig-strutture-dati`):

- list, i fogli numerati di un quaderno: stanno in fila, e se ne possono
  aggiungere e togliere. Aprire il quaderno al decimo foglio è immediato, ma
  per trovare il foglio su cui è scritta una certa cosa bisogna sfogliarli
  dall'inizio, e più sono, più tempo serve.
- tuple, le coordinate scritte a penna: una sequenza fissa, che non si può
  cancellare.
- dict, il guardaroba di un teatro: consegni il cappotto (il valore) e lo
  ritrovi con un numero (la chiave), che nel dizionario scegli tu. Il
  guardarobiere non controlla i ganci uno per uno: dal numero ricava il posto e
  va direttamente al gancio giusto, che i cappotti appesi siano dieci o
  diecimila. Poiché il posto si ricava dal numero, la chiave non deve poter
  cambiare: se qualcuno riscrivesse il numero sullo scontrino, il guardarobiere
  andrebbe al gancio sbagliato, e il cappotto resterebbe appeso dove nessuno lo
  cerca più.
- set, un sacchetto in cui i doppioni si fondono: se metti due volte lo stesso
  elemento, nel sacchetto non cambia nulla. Per sapere se un elemento c'è non
  serve frugare: come il guardarobiere, Python va direttamente al posto giusto.

`````

`````{tab} Superiore

La differenza tecnica fra queste strutture sta nella mutabilità e nella
**hashabilità**. Un oggetto è *hashable* se ha un **hash**, cioè un intero
restituito da `hash()`, che non cambia nel tempo. `list`, `dict` e `set` sono
mutabili e non hashable; `tuple` è immutabile, ma è hashable solo se lo sono
anche i suoi elementi, e solo in quel caso può fare da chiave di un dizionario.

`dict` e `set` sono tabelle hash, che dall'hash ricavano la posizione di ogni
elemento, per cui l'accesso e il test di appartenenza hanno in media complessità
$O(1)$ (nel caso peggiore, con molte collisioni, $O(n)$), contro l’$O(n)$ della
ricerca lineare in una lista. Dalla versione 3.7 il `dict` conserva l'ordine di
inserimento delle chiavi, mentre il `set` non ha un ordine definito.

La lista è un array dinamico di riferimenti. L'accesso per indice è $O(1)$, e
`append` e `pop()` in coda sono $O(1)$ ammortizzati, perché la lista cresce a
scatti e tiene dello spazio di riserva; `insert(0, x)` e `pop(0)` sono invece
$O(n)$, perché spostano di un posto tutti gli elementi. Una coda da cui si
estrae in testa si realizza quindi con `collections.deque`, che ha costo $O(1)$
alle due estremità.

Le chiavi di un `dict` e gli elementi di un `set` devono essere hashable. Per i
tipi built-in questa proprietà coincide in pratica con l'immutabilità (una
tupla che contiene una lista, ad esempio, non è hashable), e per questo una
lista non può stare in un set, ma una tupla di numeri sì.

Fuori dai tipi built-in la coincidenza viene meno. Un'istanza di una classe
definita dall'utente, infatti, è mutabile ed è hashable per default (il suo
hash deriva dall'identità dell'oggetto), finché la classe non ridefinisce
`__eq__`, il metodo che `==` chiama per confrontare due oggetti. In quel caso
Python pone `__hash__ = None` e l'istanza smette di essere hashable, a meno che
la classe non definisca un `__hash__` coerente con l'uguaglianza: oggetti
uguali devono avere hash uguale.

`````

Le operazioni più comuni hanno una scrittura breve, e ricorrono di continuo:

```python
numeri[0]            # il primo elemento (si conta da zero) -> 3
numeri[-1]           # l'ultimo, contando dalla fine        -> 5
numeri[1:4]          # una fetta: da 1 incluso a 4 escluso  -> [1, 4, 1]
numeri.append(9)     # aggiunge in coda   -> [3, 1, 4, 1, 5, 9]
numeri.remove(9)     # toglie il primo 9  -> [3, 1, 4, 1, 5]
prezzi["latte"]      # accesso per chiave -> 0.9
"pane" in prezzi     # test di appartenenza -> True
len(unici)           # quanti elementi    -> 3
```

La terza riga introduce la **fetta** (in inglese *slice*), cioè il modo di
prendere una parte di una lista invece di un elemento solo. Si scrivono due
posizioni, dette **indici**, separate dai due punti, e la seconda posizione è
esclusa. Escluderla sembra scomodo, ma ha due vantaggi: la lunghezza della
fetta è la differenza dei due indici (`[1:4]` prende tre elementi), e due fette
consecutive, come `[0:3]` e `[3:6]`, si accostano senza sovrapporsi e senza
lasciare buchi.

La fetta di una lista è una copia, per cui modificarla non cambia la lista
originale. La copia è però superficiale: la lista è nuova, ma i suoi elementi
sono gli stessi oggetti della lista di partenza. Se uno di loro è a sua volta
una lista, modificarlo attraverso la fetta cambia anche l'originale. Ad esempio,
se `righe` è `[[1, 2], [3, 4]]` e `prima` è la fetta `righe[0:1]`, dopo
`prima[0].append(9)` anche `righe` vale `[[1, 2, 9], [3, 4]]`.

Con un array di NumPy, invece, la fetta non è una copia, e modificarla cambia
l'array originale.

Le operazioni con le parentesi tonde hanno due forme. La prima è quella di
`len(unici)`, cioè la chiamata di una funzione, la stessa di `type(nome)`.

La seconda è quella di `numeri.append(9)`, che si legge da sinistra a destra
come una frase: «alla lista `numeri`, aggiungi 9». Prima del punto c'è un
oggetto (una lista, una tabella), dopo il punto un'azione che quell'oggetto sa
compiere, detta **metodo**. Hanno questa forma anche `df.head()`, dove `df` è
una tabella di Pandas, e `modello.fit(...)`, che addestra un modello. Pure
`np.array(...)` ha la forma «nome, punto, nome», ma `np` è una libreria e
`array` è una funzione che ne fa parte, non un metodo.

## Decidere e ripetere: il controllo di flusso

Con il controllo di flusso, cioè con le istruzioni che decidono quali righe
eseguire e quante volte, compare la scelta di stile più visibile di Python. Un
**blocco** è un gruppo di righe che vanno trattate insieme, come quelle che si
eseguono solo se una condizione è vera. In Python un blocco si indica con il
rientro: si scrivono i due punti, si va a capo e si sposta il testo a destra di
qualche spazio. Quegli spazi fanno parte della sintassi a tutti gli effetti,
perché sono loro a indicare dove il blocco comincia e dove finisce, e
sbagliarli è un errore come sbagliare una parola.

Cominciamo dalle decisioni: l'istruzione `if` esegue il blocco rientrato solo
se la condizione che lo precede è vera. Altrimenti si passa alle alternative:
`elif` prova un'altra condizione, ed `else` raccoglie tutti i casi rimasti.

```python
voto = 27
if voto >= 28:
    esito = "ottimo"
elif voto >= 18:      # "else if": una condizione alternativa
    esito = "promosso"
else:
    esito = "bocciato"

print(esito)          # -> promosso
```

Poiché `voto` vale 27, la prima condizione è falsa e la seconda è vera: delle
tre righe rientrate viene quindi eseguita solo la seconda.

L'ultima riga mostra il risultato con `print`, che scrive sullo schermo il
valore messo fra parentesi (il nome significa «stampare», ma la stampante non
c'entra). In un programma salvato in un file, senza `print` il calcolo avviene
ma non si vede niente.

Per ripetere ci sono due **cicli** (*loop*), e ogni esecuzione del blocco
ripetuto si chiama **iterazione**. Il `for` scorre gli elementi di un
contenitore; il `while` continua finché una condizione resta vera.

```python
for v in numeri:      # v diventa a turno ogni elemento della lista
    print(v * 2)      # -> 6, 2, 8, 2, 10, uno per riga

i = 0
while i < 3:           # ripete finché la condizione è vera
    print("iterazione", i)   # -> iterazione 0, iterazione 1, iterazione 2
    i += 1             # scorciatoia di "i = i + 1": senza, ciclo infinito
```

Con i cicli servono subito due cose. La prima è `range`, il modo abituale di
ripetere qualcosa un numero fissato di volte: `range(5)`, per esempio, produce
i numeri da 0 a 4. La seconda è il modo di abbandonare il ciclo, o l'iterazione
in corso, prima della fine: `break` interrompe il ciclo sul posto, `continue`
passa all'iterazione successiva senza eseguire il resto del blocco.

```python
for i in range(5):
    if i == 3:
        break         # esce: l'iterazione con i = 3 finisce, la 4 non parte
    if i == 1:
        continue      # salta il resto dell'iterazione, passa alla prossima
    print(i)          # -> 0, 2
```

Il `while` è il ciclo da usare con più attenzione
({numref}`fig-controllo-di-flusso`).

```{figure} ../figures/controllo-di-flusso.svg
:name: fig-controllo-di-flusso
:alt: "Diagramma di flusso di un ciclo: dall'inizio si arriva a un rombo di condizione; se la condizione è vera si entra nel corpo del ciclo, si esegue l'aggiornamento e si torna alla condizione; se è falsa si esce. Il corpo e l'aggiornamento sono racchiusi da un riquadro tratteggiato, che è il blocco rientrato."
:width: 62%

Il ciclo disegnato come diagramma di flusso. Il riquadro tratteggiato è il
blocco rientrato del codice, cioè le righe che si ripetono a ogni iterazione.
```

Il rombo, cioè la condizione, è il punto da cui nascono quasi tutti i cicli
infiniti di chi comincia. Nel `while` che stampa le iterazioni, `i += 1` è
l'istruzione che prima o poi rende falsa la condizione: senza di essa `i`
resterebbe 0, `i < 3` sarebbe vera per sempre e la freccia di ritorno
riporterebbe sempre alla stessa condizione. Si noti che un ciclo infinito non
segnala nessun errore: il programma continua semplicemente a girare, e lo si
ferma premendo `Ctrl+C` nella finestra in cui è in esecuzione.

`````{tab} Elementare

Due comodità rendono cicli e condizioni più semplici da scrivere.

La prima è che [il `for` non conta le posizioni, ma scorre gli
elementi]{.pt-matita}. In molti altri linguaggi si scrive «da zero fino alla
lunghezza, prendi l'elemento numero *i*»; in Python si dice «per ogni
elemento», e il ciclo funziona su qualunque cosa si possa percorrere un pezzo
alla volta: una lista, una stringa (un carattere alla volta), un dizionario
(una chiave alla volta). Gli indici, quando non servono, non si scrivono
affatto.

La seconda è che nelle condizioni i valori "vuoti" valgono come falsi. Una
lista vuota, la stringa vuota, il dizionario o l'insieme vuoti, lo zero (anche
`0.0`) e `None` si comportano come `False`, e quasi tutto il resto come
`True`. `None` è il modo in cui Python dice «niente»: è un valore che sta al
posto di un valore mancante.

La regola non va imparata a memoria: quando Python deve decidere, interroga il
valore stesso, che risponde se è «vuoto» oppure no.

```python
carrello = []
if carrello:                  # una lista vuota è "falsa"
    print("hai articoli")
else:
    print("carrello vuoto")   # <- viene stampato questo
```

In questo modo puoi scrivere `if carrello:` invece di `if len(carrello) > 0:`,
e la condizione dice direttamente «se nel carrello c'è qualcosa».

`````

`````{tab} Superiore

Il `for` di Python è un ciclo *for-each* costruito sul **protocollo di
iterazione** (*iterator protocol*). Funziona su qualunque oggetto *iterabile*
perché gli chiede un iteratore (`iter`) e poi, ripetutamente, l'elemento
successivo (`next`), fino all'eccezione `StopIteration` che segnala la fine.
Liste, tuple, stringhe, dizionari e generatori implementano tutti questo
protocollo, e [il ciclo ignora del tutto la loro struttura
interna]{.pt-matita}.

In particolare, `range(n)` implementa il protocollo in modo pigro (*lazy*):
produce gli indici a richiesta, senza costruire la lista in memoria.
`enumerate` restituisce le coppie `(indice, valore)`, e `zip` allinea più
sequenze, fermandosi alla più corta; con `strict=True`, dalla versione 3.10,
solleva invece un errore se le lunghezze differiscono:

```python
for i, prezzo in enumerate([1.2, 0.9]):   # 0 1.2 ; 1 0.9
    print(i, prezzo)
```

Allo stesso modo, il valore di verità di un oggetto è definito da un metodo
speciale: `__bool__`, se la classe lo definisce, e altrimenti `__len__`. Ne
segue che un contenitore vuoto vale `False`, e che la stessa regola si applica
a una classe scritta da te; se mancano entrambi i metodi, l'oggetto vale
`True`.

`````

## Funzioni: dare un nome a un blocco di lavoro

Una funzione raccoglie sotto un nome un gruppo di istruzioni, in modo da
poterle riusare senza riscriverle. Si definisce con `def` e restituisce il
risultato con `return`. I valori su cui la funzione lavora si chiamano
**argomenti**: in italiano la parola fa pensare a «ciò di cui si parla»,
mentre qui indica i dati che le passi.

```{figure} ../figures/funzioni-args-kwargs-lambda.svg
:name: fig-funzione-scatola
:alt: "Una funzione disegnata come una scatola: a sinistra entrano gli argomenti, dentro sta il corpo che li elabora, e a destra esce il valore di ritorno. Chi chiama la funzione vede soltanto ciò che entra e ciò che esce, non quello che accade dentro."
:width: 78%

La funzione disegnata come una scatola. Chi la usa deve conoscere solo i due
lati: che cosa darle e che cosa ne ottiene.
```

Nella {numref}`fig-funzione-scatola` la funzione `prezzo_scontato` riceve un
prezzo di 100 e uno sconto di 0,25, e restituisce 75. Ciò che se ne vede da
fuori, cioè gli argomenti che entrano e il valore che esce, è l’**interfaccia**
della funzione. Il principio vale in ogni linguaggio: finché l'interfaccia resta
la stessa, il corpo si può riscrivere, ottimizzare o correggere senza cambiare
una riga del codice che chiama la funzione.

```python
def area_rettangolo(base, altezza):
    return base * altezza

def saluta(nome, saluto="Ciao"):   # 'saluto' ha un valore di default
    return f"{saluto}, {nome}!"

area_rettangolo(3, 4)     # -> 12
saluta("Ada")             # -> "Ciao, Ada!"
saluta("Ada", "Salve")    # -> "Salve, Ada!"
```

L'istruzione `return` restituisce il valore al punto del programma in cui è
stata scritta la chiamata. L'espressione `area_rettangolo(3, 4)` vale quindi
12, e si può usare come qualunque altro valore: le si può dare un nome, la si
può sommare, passare a un'altra funzione o stampare.

```python
risultato = area_rettangolo(3, 4)   # il 12 va a finire in 'risultato'
print(risultato)                    # -> 12
print(area_rettangolo(3, 4) + 8)    # -> 20  (il 12 è lì, e ci si somma 8)
```

Per questo `return` e `print` non sono la stessa cosa, anche se
nell'interprete si somigliano. La funzione `print` scrive sullo schermo e non
restituisce niente a nessuno, mentre `return` restituisce un valore al
programma e non scrive niente. [Una funzione che stampasse il risultato invece
di restituirlo non si potrebbe usare dentro un calcolo più
grande]{.pt-matita}: se `area_rettangolo` stampasse il 12 senza restituirlo,
`area_rettangolo(3, 4) + 8` darebbe un errore.

Gli argomenti si possono anche passare preceduti dal loro nome, e in questo
caso l'ordine non conta più:

```python
saluta(saluto="Salve", nome="Ada")   # -> "Salve, Ada!"
```

Questa scrittura rende la chiamata più leggibile. Quando si disegna un
istogramma, il grafico che conta quanti dati cadono in ciascun intervallo,
`bins=20` dice che gli intervalli sono venti, mentre un `20` da solo costringe
chi legge a indovinare che cosa sono.

`````{tab} Elementare

Una funzione lavora come una macchinetta: dentro metti gli ingredienti (gli
argomenti), e ne esce un risultato. `area_rettangolo` prende la base e
l'altezza e restituisce l'area.

Il **valore di default** è un ingrediente preimpostato: `saluto="Ciao"`
significa "se non mi dici come salutare, uso Ciao". Puoi chiamare
`saluta("Ada")` e lasciare che sia la funzione a scegliere il saluto, oppure
passare il tuo.

C'è però un punto in cui l'immagine della macchinetta inganna, ed è la
mutabilità. Da una macchinetta vera ti aspetti soltanto il risultato; una
funzione Python, invece, se l'ingrediente è una lista può anche modificarla,
perché la lista che riceve è proprio la tua, non una copia.

```python
def aggiungi_zero(fila):
    fila.append(0)          # modifica la lista che ha ricevuto

def maiuscolo(parola):
    parola = parola.upper() # fabbrica una stringa nuova e attacca il nome a lei
    return parola

mia_lista = [1, 2]
aggiungi_zero(mia_lista)
mia_lista                   # -> [1, 2, 0]   la mia lista è cambiata

mia_parola = "ciao"
maiuscolo(mia_parola)       # -> 'CIAO'
mia_parola                  # -> 'ciao'      la mia stringa è intatta
```

La differenza sta in ciò che la funzione fa al valore: `append` modifica la
lista sul posto, mentre `.upper()` non può modificare una stringa (nessuna
operazione può farlo) e quindi ne restituisce una nuova.

In generale, quando una funzione cambia i tuoi dati senza che tu l'abbia
chiesto, la causa è quasi sempre un metodo che modifica sul posto l'oggetto
ricevuto.

Lo stesso fenomeno ha un'altra conseguenza, che riguarda proprio il
valore di default. Se quel valore è una lista, la lista viene costruita una
volta sola, quando Python legge la riga con `def`, e resta la stessa a ogni
chiamata: chi ci aggiunge qualcosa la ritrova già piena la volta dopo. Se il
default è `spesa=[]` e la funzione aggiunge a `spesa` ciò che riceve e la
restituisce, la chiamata con `"pane"` dà `["pane"]`, ma quella dopo, con
`"latte"`, dà `["pane", "latte"]`. Per questo un valore di default è quasi
sempre un numero, una stringa, oppure `None`, e la lista si crea dentro la
funzione.

Anche una funzione senza `return`, come `aggiungi_zero`, restituisce qualcosa,
cioè `None`: se ne stampi il risultato vedi scritto `None`, il modo in cui la
funzione dice «da me non torna indietro niente».

`````

`````{tab} Superiore

Nella definizione `def saluta(nome, saluto="Ciao")`, `nome` e `saluto` sono i
**parametri**; nella chiamata `saluta("Ada", "Salve")`, `"Ada"` e `"Salve"`
sono gli argomenti. Python passa gli argomenti per assegnazione (*call by
sharing*): ogni parametro diventa un nuovo nome per lo stesso oggetto passato
dal chiamante, che non viene copiato.

L'effetto sul chiamante dipende da ciò che la funzione fa del parametro.
Riassegnarlo dentro la funzione (`fila = fila + [0]`) non modifica l'oggetto
del chiamante, mentre mutarlo (`fila.append(0)`, e anche `fila += [0]` su una
lista) lo modifica per tutti i nomi che vi fanno riferimento. Non si tratta
quindi né di un passaggio «per valore» né di un passaggio «per riferimento» nel
senso di C++.

Gli argomenti si passano per posizione o per nome (*keyword*); la chiamata
`saluta(nome="Ada", saluto="Salve")`, per esempio, equivale alla precedente,
ma rende esplicito il ruolo di ciascun valore. Fra i parametri posizionali,
quelli con un default vengono dopo quelli obbligatori (`def g(a=1, b)` è un
errore di sintassi). Dopo un `*` isolato cominciano invece i parametri
*keyword-only*, che si passano solo per nome e che possono essere obbligatori
anche se seguono parametri con un default (`def f(a=1, *, b)` è legale, e `b`
va passato).

Numerose firme di scikit-learn, e quelle di PyTorch con molti parametri
(`Adam`, `DataLoader`), hanno un asterisco isolato nell'elenco dei parametri.
Obbligare a scrivere il nome degli argomenti, infatti, rende leggibile il
codice del chiamante, e permette di aggiungere parametri senza rendere
incompatibile il codice esistente.

Il valore di default è valutato una sola volta, al momento della definizione.
Per questo un oggetto mutabile non va mai usato come default
(`def f(x, acc=[])`), perché `acc` sarebbe condiviso fra tutte le chiamate: si
scrive `acc=None`, e la lista si crea nel corpo della funzione.

Le funzioni in Python sono oggetti *first-class*: si possono assegnare a
variabili, passare ad altre funzioni e restituire come risultato. Quanto al
valore di ritorno, in assenza di un `return` esplicito una funzione restituisce
`None`.

Per le funzioni da usare una volta sola c'è una forma compatta, la **lambda**:
una funzione anonima che sta su una riga e restituisce il valore dell'unica
espressione che contiene.

```python
# lambda x: x ** 2   fa lo stesso lavoro di   def quadrato(x): return x ** 2
# ma non si scrive «quadrato = lambda x: ...»: se le serve un nome, usa def.

# l'uso tipico: passarla a qualcosa che si aspetta una funzione
coppie = [("Grace", 45), ("Ada", 36), ("Alan", 41)]
sorted(coppie, key=lambda c: c[1])       # ordina per età
# -> [('Ada', 36), ('Alan', 41), ('Grace', 45)]
```

La lambda è adatta a un'espressione breve da passare a `sorted`, `map`,
`filter` o alle API di scikit-learn e PyTorch che accettano un *callable*. Se
la logica supera la riga, o se la funzione ha bisogno di un nome per essere
capita, si usa `def`.

`````

## List comprehension: l'idioma pythonico

Costruire una lista trasformandone un'altra è un'operazione così comune che
Python ha una sintassi dedicata, la **list comprehension**. Il nome viene dalla
matematica, dove un insieme si può definire *per elencazione* (0, 1, 4, 9, …)
oppure, come fa questa scrittura, *per comprensione* («i quadrati dei numeri da
0 a 9»). Un ciclo esplicito ottiene lo stesso risultato, ma la comprehension lo
esprime in una riga, e chi programma in Python la legge a colpo d'occhio:

```{figure} ../figures/codice-pythonic-stile.svg
:name: fig-stile-pythonico
:alt: "Due versioni dello stesso programma affiancate, che partono dagli stessi quattro valori. A sinistra la versione goffa, otto righe: due cicli che scorrono gli indici, una somma accumulata a mano e una lista vuota riempita un elemento alla volta. A destra la versione idiomatica, due sole istruzioni, di cui una list comprehension che si legge come la frase che descrive il risultato."
:width: 100%

Lo stesso risultato scritto in due modi: la versione di destra nomina il
risultato invece di descrivere la procedura per ottenerlo.
```

Il codice si dice «pythonico» quando usa le forme che il linguaggio offre per
un compito, invece di riprodurre a mano le procedure tipiche di altri
linguaggi. La {numref}`fig-stile-pythonico` ne mostra un caso: [la
comprehension si legge come una frase che descrive il risultato]{.pt-matita},
e chi la scorre non deve simulare mentalmente il ciclo per capire che cosa
produrrà.

```python
# la via lunga
quadrati = []
for n in range(10):        # range(10): i dieci numeri da 0 a 9
    quadrati.append(n ** 2)          # ** è l'elevamento a potenza

# la via pythonica: stesso risultato, una riga
quadrati = [n ** 2 for n in range(10)]

# con filtro: solo i numeri pari
pari = [n for n in range(10) if n % 2 == 0]    # -> [0, 2, 4, 6, 8]
```

Nell'ultima riga lavorano insieme due operatori. Il primo è `%`, che qui calcola
il resto della divisione (`7 % 2` dà 1); il secondo è `==`, che chiede «sono
uguali?». `n % 2 == 0` significa quindi «il resto della divisione di `n` per due
è zero», cioè «`n` è pari», e la riga intera si legge quasi come una frase
italiana: «`n`, per ogni `n` da 0 a 9, se `n` è pari».

La stessa forma esiste per i dizionari (`{n: n ** 2 for n in range(3)}` dà
`{0: 0, 1: 1, 2: 4}`) e per i set, dove non ci sono i due punti. Con le
parentesi tonde, oppure senza parentesi quando è l'unico argomento di una
funzione, si ottiene un’**espressione generatrice** (*generator expression*),
che produce i valori uno alla volta invece di costruire la lista, e quindi non
li tiene tutti in memoria. È la forma giusta quando i valori servono una volta
sola, uno dopo l'altro, come in
`sum(n ** 2 for n in range(10))`: una volta prodotti non ci sono più, e, se
l'espressione sta in una variabile, sommarla di nuovo dà 0. La variabile del
ciclo, infine, esiste solo dentro la comprehension: fuori non è definita, e una
variabile con lo stesso nome, se esisteva già, conserva il suo valore.

## Quando il programma si rompe: il traceback e le eccezioni

Prima o poi una riga fallisce, e Python risponde con un **traceback**, cioè una
ricostruzione dell'errore, stampata un attimo prima che il programma si fermi.
Consideriamo un programma, salvato in un file `errore.py`, che chiede il voto
di una persona assente dal registro:

```{code-block} python
:class: pt-non-eseguibile

voti = {"Ada": 30, "Bruno": 28}

def voto_di(nome):
    return voti[nome]

print(voto_di("Carla"))
```

Eseguito con `python3 errore.py`, il programma si ferma con questo messaggio:

```text
Traceback (most recent call last):
  File "/home/utente/errore.py", line 6, in <module>
    print(voto_di("Carla"))
          ~~~~~~~^^^^^^^^^
  File "/home/utente/errore.py", line 4, in voto_di
    return voti[nome]
           ~~~~^^^^^^
KeyError: 'Carla'
```

[Un traceback si legge dal fondo]{.pt-matita}. L'ultima riga dice *che cosa*
è successo, in questo caso `KeyError: 'Carla'`, cioè «ho cercato la chiave
`Carla` e non c'era». Le righe sopra dicono *dove* è successo: ogni coppia
«`File`, `line`» è un passaggio della catena di chiamate che il programma stava
eseguendo, dalla prima chiamata, in cima, fino alla riga che ha causato
l'errore, in fondo. Nell'esempio i passaggi sono due: la riga 6 ha chiamato
`voto_di`, e dentro `voto_di` è fallita la riga 4.

Le tilde (`~`) e gli accenti circonflessi (`^`) sotto ciascuna riga, che
compaiono da Python 3.11, indicano la parte esatta dell'istruzione da cui viene
l'errore, e in una riga lunga sono l'indicazione più utile del traceback.

In Python un errore di questo genere si chiama **eccezione** (*exception*), e
si dice che viene *sollevata*. Quando un'eccezione viene sollevata, il
programma smette di eseguire le righe e risale la catena delle chiamate fino a
un punto del codice che sappia gestirla; se non lo trova, si ferma e stampa il
traceback.

`````{tab} Elementare

Invece di lasciare che il programma si schianti, puoi mettere un paracadute
attorno alla riga che può cadere. Sopra la riga scrivi `try:` («prova»); sotto
scrivi `except` («se è andata male») con il nome dell'incidente che ti aspetti,
e poi che cosa fare in quel caso: `except KeyError:` si legge «se la chiave non
c'era». Il paracadute si mette attorno alla riga fragile, non attorno al
programma intero, e si apre solo per quell'incidente: un paracadute che
coprisse tutto nasconderebbe anche gli errori che avresti voluto vedere.

`````

`````{tab} Superiore

Le eccezioni si gestiscono con il costrutto `try`/`except`, e la regola è
catturare il meno possibile. Il costrutto si usa così:

- si dichiara sempre *quale* eccezione ci si aspetta (`except KeyError:`),
  perché un `except:` generico cattura qualunque eccezione, compreso il
  `Ctrl+C` con cui si vorrebbe fermare il programma, e rende silenzioso ogni
  guasto;
- con `except KeyError as e:` l'oggetto che rappresenta l'eccezione viene
  assegnato a `e`, e ne contiene il messaggio;
- `raise` senza argomenti, dentro un `except`, rilancia l'eccezione appena
  catturata: si usa quando si vuole registrare il guasto senza nasconderlo;
- i rami facoltativi sono `else`, eseguito solo se il `try` non solleva
  eccezioni, e `finally`, eseguito in ogni caso, che è il posto delle
  operazioni di pulizia (chiudere un file, rilasciare una risorsa). Il
  costrutto `with` automatizza il compito di `finally`.

Lo stile che ne risulta si chiama **EAFP** (*easier to ask forgiveness than
permission*): si tenta l'operazione e se ne gestisce l'eventuale fallimento,
invece di controllare tutto in anticipo (`if nome in voti: ...`, lo stile
*look before you leap*). In Python l'EAFP è idiomatico anche per una ragione
pratica: fra il controllo e l'uso la situazione può cambiare (un file
cancellato, un altro thread che modifica il dizionario), mentre con il `try` si
compie un'unica operazione.

Per il caso particolare di una chiave che può mancare esiste una scorciatoia,
`voti.get(nome)`, che restituisce `None` (o il secondo argomento, come in
`voti.get(nome, 0)`) invece di sollevare `KeyError`. Il `try` serve quindi
quando la gestione dell'errore non si riduce a un valore di ripiego.

`````

Vediamo `try`/`except` all'opera sul programma dei voti:

```python
voti = {"Ada": 30, "Bruno": 28}

def voto_di(nome):
    try:
        return voti[nome]
    except KeyError:
        return f"{nome} non è a verbale"

print(voto_di("Bruno"))
print(voto_di("Carla"))
```

```text
28
Carla non è a verbale
```

Adesso la chiave mancante è un caso previsto: invece di fermarsi, il programma
risponde con un messaggio scelto da chi l'ha scritto.

## Un assaggio di oggetti: le classi

Le librerie si usano quasi sempre attraverso oggetti, e saper leggere il codice
che li usa serve fin da subito. Un **oggetto** è un elemento che Python tiene in
memoria e che porta con sé due cose: dei dati e le azioni che sa compiere su
quei dati, cioè i metodi che si scrivono dopo il punto. In Python, anzi,
*tutto* è un oggetto, compresi i numeri, le stringhe, le liste e perfino le
funzioni.

Quando ti servono oggetti su misura, definisci una **classe**, cioè un tipo
nuovo. La classe stabilisce quali dati, detti **attributi**, ha ogni oggetto di
quel tipo e che cosa sa fare (i metodi). La classe `Sensore`, ad esempio, può
stabilire che ogni sensore abbia un nome e un elenco di letture, e che sappia
calcolarne la media.

```{figure} ../figures/oop-classi-attributi-metodi.svg
:name: fig-classe-istanze
:alt: "A sinistra la classe Sensore, che elenca gli attributi e i metodi senza valori. A destra tre istanze create dalla classe: hanno la stessa struttura ma valori diversi negli attributi, e condividono gli stessi metodi."
:width: 92%

La classe `Sensore` e tre sue istanze. Ogni istanza ha i propri valori, mentre i
metodi restano quelli della classe.
```

Ogni oggetto costruito da una classe è un’**istanza** di quella classe
({numref}`fig-classe-istanze`). La parola viene dall'inglese *instance*,
«esemplare», e non ha niente a che vedere con l'istanza che si presenta a un
ufficio.

```python
class Punto:
    def __init__(self, x, y):    # il metodo che prepara un nuovo oggetto: si
        self.x = x               # chiama sempre così, con due trattini bassi
        self.y = y               # prima e due dopo. 'self' è l'oggetto stesso

    def distanza_origine(self):
        return (self.x ** 2 + self.y ** 2) ** 0.5   # ** 0.5 = radice quadrata

p = Punto(3, 4)
p.distanza_origine()     # -> 5.0   (il triangolo 3, 4, 5 di Pitagora)
```

`````{tab} Elementare

Una classe è come uno stampo per biscotti: `Punto` è lo stampo, e ogni `p` che
crei è un biscotto diverso fatto con lo stesso stampo, con i propri attributi
`x` e `y`. La parola `self` è il modo in cui l'oggetto parla di sé stesso, e
nelle chiamate non si scrive: con `Punto(3, 4)` Python prepara un biscotto nuovo
e fa partire da solo `__init__`, a cui passa quel biscotto come `self`, insieme
al 3 e al 4.

La stessa forma torna in quasi tutto il codice di machine learning. Un modello
di scikit-learn è un oggetto a cui si dice `.fit` (impara da questi dati) e poi
`.predict` (adesso prevedi); una rete neurale in PyTorch è un oggetto costruito
da una classe, con dentro i propri parametri, cioè i numeri che l'addestramento
ritocca. [Chi riconosce lo stampo legge quel codice senza doverlo
studiare]{.pt-matita}.

`````

`````{tab} Superiore

`__init__` è l’**inizializzatore** (*initializer*), che nell'uso comune si
chiama costruttore. Python lo esegue quando si scrive `Punto(3, 4)`, su un
oggetto appena creato da `__new__`, che è il costruttore in senso stretto e che
quasi mai si ridefinisce. `self` è il riferimento esplicito all'istanza, primo
parametro di ogni metodo, e gli attributi assegnati con `self.x = x` sono
attributi d'istanza.

L’**ereditarietà** (*inheritance*) permette di definire una classe più
specifica a partire da una esistente. La classe derivata eredita attributi e
metodi dalla classe base, può ridefinirne alcuni e chiama l'inizializzatore
della base con `super()`.

```python
class Punto3D(Punto):
    def __init__(self, x, y, z):
        super().__init__(x, y)          # la parte che viene da Punto
        self.z = z

    def distanza_origine(self):         # sostituisce il metodo ereditato
        return (self.x ** 2 + self.y ** 2 + self.z ** 2) ** 0.5

Punto3D(1, 2, 2).distanza_origine()     # -> 3.0
isinstance(Punto3D(1, 2, 2), Punto)     # -> True
```

È la forma con cui si scrive una rete in PyTorch: `class Rete(nn.Module)`
eredita da `nn.Module`, e senza la riga `super().__init__()` l'assegnazione di
uno strato a `self` fallisce con `AttributeError: cannot assign module before
Module.__init__() call`.

`````

## I decoratori: la `@` che troverai ovunque

Nel codice di PyTorch e di scikit-learn si incontrano spesso righe come
`@torch.no_grad()` sopra la definizione di una funzione. Una riga così applica
alla funzione un **decoratore** (*decorator*), che può aggiungere qualcosa prima
e dopo la funzione senza cambiarne il codice.

```{figure} ../figures/decorator-property.svg
:name: fig-decoratore
:alt: "Schema di una funzione avvolta da un decoratore: gli argomenti entrano nel wrapper esterno, che esegue del codice prima, chiama la funzione originale racchiusa al suo interno, esegue del codice dopo, e infine restituisce il risultato al chiamante."
:width: 88%

Un decoratore funziona come un involucro: la funzione originale resta intatta
al centro, e chi la chiama passa, prima e dopo, per il codice dell'involucro.
```

Nella {numref}`fig-decoratore` il decoratore si chiama `cronometra`, e il suo
involucro misura il tempo: prima fa partire un cronometro, poi esegue
`addestra()`, alla fine stampa la durata. [La `@` è una scorciatoia di
scrittura]{.pt-matita}: mettere `@cronometra` sopra la definizione di una
funzione vuol dire passare la funzione a `cronometra` e dare il suo nome a ciò
che `cronometra` restituisce, cioè all'involucro.

`````{tab} Elementare

All'ingresso di un laboratorio c'è un custode con un cronometro, seduto al suo
banco. Chi vuole parlare con la ricercatrice della stanza in fondo passa di lì:
il custode fa partire il cronometro, lo lascia entrare e all'uscita annota
quanto è durata la visita. La ricercatrice lavora come sempre, e del cronometro
non sa niente. Un decoratore è quel custode, e la ricercatrice è la funzione
che il decoratore avvolge.

Per mettere il custode al suo banco servono due fatti, che in Python valgono per
tutte le funzioni. Il primo è che il nome di una funzione è la targa sulla porta
della stanza, e le parentesi sono il gesto di bussare. Una stanza può avere due
targhe, e una targa si può staccare e riappendere altrove, senza che la stanza
cambi.

```python
def buongiorno():
    return "Buongiorno!"

copia = buongiorno    # nessuna parentesi: non la chiamo, le do un secondo nome
copia()               # -> 'Buongiorno!'   chiamare 'copia' chiama 'buongiorno'
```

Il secondo è che una funzione può costruire un'altra funzione e restituirla, e
la funzione nuova ricorda con che cosa è stata costruita. Se ne chiedi una
costruita con il 3, triplicherà tutto quello che riceve, anche molto tempo
dopo: se le dai cinque, restituisce quindici.

```python
def moltiplicatore(n):        # fabbrica funzioni, non numeri
    def moltiplica(x):
        return x * n          # 'n' è quello passato a 'moltiplicatore'
    return moltiplica         # niente parentesi: restituisce la funzione

triplica = moltiplicatore(3)  # ora 'triplica' è una funzione
triplica(5)                   # -> 15
```

Il custode con il cronometro si costruisce allo stesso modo, con una
differenza: invece di un numero riceve la porta, cioè la funzione da
sorvegliare.

```python
import time

def cronometra(funzione):         # riceve una funzione...
    def involucro():              # ...e ne prepara una versione avvolta
        inizio = time.perf_counter()      # un cronometro molto preciso
        risultato = funzione()            # qui in mezzo gira l'originale
        print(f"ci ha messo {time.perf_counter() - inizio:.2f} secondi")
        return risultato
    return involucro              # restituisce l'involucro, non il risultato

@cronometra                       # equivale a: addestra = cronometra(addestra)
def addestra():
    time.sleep(0.3)               # facciamo finta di lavorare
    return "fatto"

addestra()        # stampa il tempo (circa 0.30 s), poi restituisce 'fatto'
```

Nel codice il custode si chiama `involucro`, e sta dentro `cronometra` perché
è lì che riceve la porta da sorvegliare: solo una funzione nata lì dentro se la
ricorda. `cronometra`, poi, finisce con `return involucro`, senza parentesi:
restituisce il custode, senza ancora far passare nessuno.

Con la riga `@cronometra` il custode si siede al banco, e da quel momento chi
cerca `addestra` trova lui. Dietro di lui c'è ancora la funzione originale, che
dorme per tre decimi di secondo e risponde `"fatto"`, mentre sul foglio del
custode viene annotato 0.30.

Questo custode, però, fa passare solo chi arriva a mani vuote: `involucro` non
accetta argomenti, e se la funzione da avvolgere ne richiede, il programma si
ferma prima ancora di cronometrare. Un custode che lascia passare chiunque
accetta tutto quello che il visitatore porta e lo consegna identico alla
ricercatrice; in Python quel «tutto» si scrive con gli asterischi: `*args`
raccoglie gli argomenti passati in ordine, `**kwargs` quelli passati con il loro
nome. Si scrivono in due punti: `def involucro(*args, **kwargs):` li riceve, e
`funzione(*args, **kwargs)` li consegna all'originale.

C'è anche un inconveniente: vista da fuori, la stanza adesso porta la targa del
custode, e chi chiede il nome della funzione (`addestra.__name__`) si sente
rispondere `involucro`. Finché il programma funziona è un fastidio piccolo;
quando si cerca un guasto, però, dieci funzioni cronometrate rispondono tutte
`involucro`, e dal nome non si capisce quale sia quella sbagliata. Per questo,
sopra `def involucro`, si mette la riga `@functools.wraps(funzione)`, che
ricopia sul custode la targa della funzione scritta fra parentesi; `functools`
sta nella libreria standard e si importa, come `time`.

`@torch.no_grad()` mette al banco un custode di un altro genere: per tutta la
durata della visita tiene spento il calcolo dei gradienti, le quantità con cui
una rete neurale impara, e all'uscita lo riporta com'era. Serve quando la rete
deve solo rispondere, e non più imparare.

`````

`````{tab} Superiore

Due requisiti distinguono un decoratore didattico da uno utilizzabile in
pratica: accettare qualunque firma e non alterare l'identità della funzione
avvolta. L'involucro sostituisce l'originale, quindi deve poter ricevere gli
stessi argomenti. A questo servono `*args`, che raccoglie in una tupla tutti
gli argomenti passati per posizione, e `**kwargs`, che raccoglie in un
dizionario tutti quelli passati per nome. Per la stessa ragione `__name__`,
`__doc__` e la firma diventano quelli dell'involucro, a danno di `help()`, dei
debugger e di qualunque codice che faccia introspezione. Il rimedio è una riga,
`functools.wraps`:

```python
import functools
import time

def cronometra(funzione):
    @functools.wraps(funzione)             # ricopia nome, docstring, annotazioni
    def involucro(*args, **kwargs):        # accetta qualunque argomento...
        inizio = time.perf_counter()
        risultato = funzione(*args, **kwargs)   # ...e lo gira all'originale
        print(f"{funzione.__name__}: {time.perf_counter() - inizio:.3f}s")
        return risultato
    return involucro

@cronometra
def addestra(epoche, lr=0.1):
    time.sleep(0.05 * epoche)
    return "fatto"

addestra(2, lr=0.01)          # -> "fatto", preceduto dal tempo
addestra.__name__             # 'addestra', non 'involucro'
```

Le parentesi di `@torch.no_grad()`, però, hanno un'altra origine rispetto a
quelle di un decoratore con parametri. `torch.no_grad` è una classe, e non una
funzione: `torch.no_grad()` costruisce un oggetto. Quell'oggetto ha due usi,
perché definisce sia `__enter__` e `__exit__`, che `with` esegue all'ingresso e
all'uscita del blocco, sia `__call__`, che riceve la funzione scritta sotto `@`
e la restituisce avvolta in un `with torch.no_grad()`. Per questo `with` e `@`
hanno lo stesso effetto. PyTorch accetta anche `@torch.no_grad` senza parentesi,
perché la classe, se riceve direttamente una funzione, costruisce da sé
l'oggetto e gliela passa.

I decoratori che prendono parametri, come
`@functools.lru_cache(maxsize=128)`, hanno invece un livello in più: sono
funzioni che *restituiscono* il decoratore. Si passano i parametri e si
ottiene il decoratore, al decoratore si passa la funzione, e solo allora la
funzione avvolta si può chiamare.

Un decoratore affine è `@property`, che presenta come attributo il risultato
di un metodo. Serve quando un valore va calcolato a partire da altri dati, o va
validato, ma si vuole continuare a scrivere `oggetto.valore` invece di
`oggetto.get_valore()`:

```python
import numpy as np

class Modello:
    def __init__(self, pesi):
        self._pesi = pesi

    @property
    def n_parametri(self):                 # si legge come attributo...
        return sum(p.size for p in self._pesi)

m = Modello([np.zeros((3, 4)), np.zeros(4)])
m.n_parametri                              # -> 16, e senza le parentesi
```

In scikit-learn e PyTorch alcune grandezze si leggono come attributi
(`modello.coef_`, `tensore.shape`) e altre si ottengono chiamando un metodo
(`modello.predict(X)`): di solito la scelta indica se il valore è un dato già
disponibile o un calcolo da eseguire.

`````

### `with`: lo stesso gesto su un blocco

C'è un secondo modo di dire «per la durata di questo blocco, cambia qualcosa e
poi rimetti a posto», ed è la parola chiave `with`. L'esempio classico è la
lettura di un file dal disco. La funzione `open` apre il file e restituisce un
oggetto da cui si legge il testo con `f.read()`, e un file aperto va sempre
richiuso, altrimenti resta occupato.

```{code-block} python
:class: pt-non-eseguibile

with open("dati.csv") as f:      # il file si apre...
    testo = f.read()
                                 # ...e si chiude da solo, anche in caso di errore
```

Nella prima riga la parola `as` significa «e chiamalo»: `open` restituisce
l'oggetto che rappresenta il file aperto, e `as f` gli dà il nome `f`, che si
usa dentro il blocco. Il nome lo scegli tu; `f` è solo una consuetudine.

L'oggetto usato con `with` si chiama **context manager** («gestore di
contesto») e definisce che cosa fare all'ingresso del blocco e che cosa
all'uscita. [L'utilità sta tutta nella seconda metà, cioè nel rimettere a
posto]{.pt-matita}: chiudere il file, liberare la memoria, riaccendere ciò che
si era spento. Il ripristino avviene in ogni caso, anche quando dentro il
blocco il programma incontra un guasto e solleva un'eccezione.

In PyTorch lo incontrerai soprattutto in questa forma:

```{code-block} python
:class: pt-non-eseguibile

with torch.no_grad():            # dentro il blocco niente gradienti
    previsioni = modello(x)
```

Questa forma equivale al decoratore `@torch.no_grad()` e ne cambia soltanto
l'ambito: il decoratore avvolge un'intera funzione, `with` un singolo blocco.

## Un thread alla volta: il GIL

Un computer di oggi ha quattro, otto, sedici nuclei di calcolo (*core*), cioè
può eseguire altrettanti calcoli nello stesso istante. Viene quindi naturale
pensare che, per andare più in fretta, basti dividere il lavoro fra i nuclei,
avviando più **thread**, cioè più linee di lavoro che procedono insieme dentro
lo stesso programma. Con i thread di Python, però, il calcolo scritto in Python
non si divide in questo modo, e la ragione è il GIL.

`````{tab} Elementare

**GIL** sta per *global interpreter lock*, «il lucchetto dell'interprete». Il
GIL funziona come una cucina professionale con un solo coltello.

Puoi assumere quattro cuochi, ma il coltello è uno: mentre uno taglia, gli
altri tre restano fermi. Assumerne altri non fa uscire i piatti più in fretta,
perché il coltello deve passare di mano in mano, e il tempo perso nei passaggi
annulla il poco che si potrebbe risparmiare.

Il coltello è uno per una ragione precisa: la cucina tiene un unico registro di
ciò che è ancora in uso e di ciò che si può sparecchiare, e due mani che lo
aggiornassero insieme lo rovinerebbero.

In un programma i cuochi sono i thread, che condividono tutto, come quattro
cuochi nella stessa cucina. Il coltello è il permesso di eseguire istruzioni
Python, e ce n'è uno solo, per cui lavora un thread alla volta. Ne viene una
regola pratica:

- se il lavoro consiste nell'aspettare (scaricare pagine, leggere file,
  interrogare un database), i thread aiutano davvero: mentre un thread aspetta,
  posa il coltello, e gli altri lavorano;
- se il lavoro consiste nel calcolare, i thread non servono a niente. Per usare
  più nuclei in parallelo bisogna avviare **processi** separati, che sono
  cucine diverse, ciascuna con il proprio coltello.

I processi hanno a loro volta uno svantaggio: non condividono la memoria,
quindi tutto ciò che si scambiano va impacchettato, spedito e riaperto
dall'altra parte. Per questo si avviano una volta sola e si tengono attivi,
invece di crearne uno nuovo per ogni piccola parte del lavoro.

In pratica, però, il problema pesa molto meno di quanto la cucina con un solo
coltello faccia temere. Quando il calcolo vero avviene dentro NumPy o PyTorch,
quelle librerie posano il coltello prima di cominciare, perché i loro calcoli
sono scritti in linguaggi come il C, già tradotti in istruzioni per il
processore, e non hanno bisogno dell'interprete. Nel codice che addestra
modelli ed esegue grandi calcoli numerici, perciò, il coltello resta libero
quasi sempre.

`````

`````{tab} Superiore

Il **Global Interpreter Lock** è un mutex dell'implementazione di riferimento
di Python (CPython) che protegge lo stato interno dell'interprete. In
particolare protegge il **conteggio dei riferimenti** (*reference counting*),
con cui ogni oggetto tiene traccia di quanti riferimenti puntano a lui (un
nome, un posto in una lista, un attributo). Il conteggio dei riferimenti è il
meccanismo principale con cui CPython libera la memoria; il `gc` vero e
proprio si aggiunge a esso e serve a raccogliere i cicli di riferimenti.

La conseguenza del GIL è netta: in ogni istante un solo thread per interprete
esegue bytecode Python. Si tratta di una scelta di implementazione e non di una
proprietà del linguaggio, tanto che Jython e IronPython non hanno il GIL; è
però la scelta dell'interprete che tutti usano.

In Python ci sono quindi tre vie alla concorrenza, che vanno tenute distinte
perché risolvono problemi diversi:

- **`threading`** usa thread veri del sistema operativo, con memoria
  condivisa, che il GIL serializza sul bytecode. Il GIL viene però rilasciato
  durante le operazioni di I/O bloccanti e dentro le estensioni C che lo
  dichiarano. È utile per il lavoro **I/O-bound** e inutile per quello
  **CPU-bound**.
- **`multiprocessing`** avvia processi separati, ciascuno con il proprio
  interprete e il proprio GIL, e ottiene così un parallelismo reale sui nuclei.
  Lo svantaggio è che la memoria non è condivisa: argomenti e risultati devono
  essere serializzati (`pickle`), e con tensori grandi la serializzazione può
  richiedere più tempo di quanto il parallelismo ne faccia risparmiare.
- **`asyncio`** usa un solo thread, con un multitasking cooperativo su un ciclo
  di eventi (*event loop*), in cui un `await` cede esplicitamente il controllo.
  Non offre parallelismo di calcolo, ma gestisce decine di migliaia di attese
  contemporanee senza il costo di altrettanti thread. È il modello dei server e
  dei client che interrogano le API dei modelli, dove il tempo trascorre
  nell'attesa della rete.

In pratica, però, il GIL pesa meno di quanto sembri, perché NumPy e PyTorch lo
rilasciano durante le operazioni pesanti. Queste operazioni girano in codice C
o in routine di calcolo compilate apposta per il processore (BLAS) o per la
scheda grafica (CUDA), che sono già multi-thread al loro interno. Una
moltiplicazione fra matrici di numeri decimali usa perciò tutti i nuclei anche
quando la chiama un solo thread Python. Anche queste routine si chiamano
*kernel*, parola che nei notebook indica tutt'altro, cioè il processo che
esegue le celle.

Il GIL torna a pesare sul codice Python puro: i cicli sui campioni, le
trasformazioni scritte in Python, il *preprocessing*. Per questo il
`DataLoader` di PyTorch avvia processi con `num_workers`, e per la stessa
ragione `DataParallel`, che pilota più GPU da un solo processo, è sconsigliato
in favore di `DistributedDataParallel`, che usa un processo per ogni GPU.

```{admonition} Il GIL non è per sempre
:class: note
Con la PEP 703 il GIL sta diventando opzionale. CPython 3.13 ha introdotto una
*build* sperimentale senza GIL (*free-threading*), e con la PEP 779 quella
build passa, in CPython 3.14, da sperimentale a ufficialmente supportata, pur
non essendo ancora quella predefinita. Sul codice a thread singolo resta un
rallentamento, che la documentazione di CPython 3.14 indica «attorno al 5-10%,
a seconda della piattaforma e del compilatore C». Nel 3.13 era circa il 40%
sulla suite pyperformance, soprattutto perché l’interprete adattivo della PEP
659 era disattivato nella build senza GIL; dal 3.14 è attivo. Renderla la build
predefinita è una terza fase, annunciata ma non ancora datata.

Da Python 3.14 esiste anche una quarta via per usare più nuclei senza
processi: i sub-interpreti (`concurrent.interpreters`, PEP 734), ciascuno con
il proprio GIL dentro lo stesso processo.
`concurrent.futures.InterpreterPoolExecutor` li usa come un pool di thread,
con un costo di avvio e di memoria ancora alto e pochi oggetti condivisibili.
È una materia in movimento; ciò che resta vero è la distinzione fra il lavoro
che aspetta e il lavoro che calcola, e il fatto che condividere la memoria e
condividere i nuclei sono due problemi diversi.
```

`````

Che i thread non aiutino a calcolare, e aiutino invece ad aspettare, si può
verificare di persona con una misura. Per leggerla bisogna distinguere fra il
tempo di parete e il tempo di CPU. Il **tempo di parete** (*wall-clock time*) è
quello dell'orologio appeso al muro, cioè quanto si è aspettato; il **tempo di
CPU** è quanto lavoro ha fatto il processore, sommato su tutti i thread. Un
programma che aspetta un file per un secondo, ad esempio, impiega un secondo di
tempo di parete e quasi niente di tempo di CPU: servono quindi tutti e due i
tempi per distinguere un thread che lavora da uno che aspetta.

Il programma che esegue la misura prova cinque casi: lo stesso calcolo
eseguito in sequenza e con quattro thread, la stessa attesa in sequenza e con
quattro thread, e il calcolo diviso fra quattro processi. Per i primi quattro
casi stampa due tempi, per il quinto soltanto uno, perché il programma (il
*padre*) non vede il tempo di CPU dei processi che avvia (i *figli*). Con i
thread, `ex.map(funzione, lavori)` chiama la funzione una volta per ogni lavoro,
e `list` raccoglie i risultati, che qui non servono.

```python
import multiprocessing as mp
import sys
import time
from concurrent.futures import ThreadPoolExecutor   # un gruppo di thread

def calcola(n):
    """Lavoro puro di CPU: nessun file, nessuna rete, solo somme."""
    return sum(i * i for i in range(n))

def aspetta(secondi):
    """Lavoro puro di attesa: il processore non fa niente."""
    time.sleep(secondi)

def durata(funzione, lavori, thread=1):
    """Esegue i lavori e restituisce (tempo di parete, tempo di CPU)."""
    t0, c0 = time.perf_counter(), time.process_time()
    if thread == 1:
        [funzione(x) for x in lavori]
    else:
        with ThreadPoolExecutor(thread) as ex:
            list(ex.map(funzione, lavori))  # i thread si dividono i lavori
    return time.perf_counter() - t0, time.process_time() - c0

# Il trattino basso dentro un numero è solo un separatore per l'occhio:
# 2_000_000 è due milioni, e Python lo legge come se non ci fosse.
# La lista per un numero, invece, la ripete: [x] * 4 fa una lista di quattro x.
CPU = [2_000_000] * 4        # quattro lavori di calcolo identici
ATTESE = [0.25] * 4          # quattro attese da un quarto di secondo

for etichetta, funzione, lavori, thread in [
    ("CPU, in sequenza    ", calcola, CPU, 1),
    ("CPU, con 4 thread   ", calcola, CPU, 4),
    ("attesa, in sequenza ", aspetta, ATTESE, 1),
    ("attesa, con 4 thread", aspetta, ATTESE, 4),
]:
    parete, cpu = durata(funzione, lavori, thread)
    print(f"{etichetta}: parete {parete:.2f} s | CPU {cpu:.2f} s")

# I processi hanno ciascuno il proprio interprete, quindi il proprio GIL.
def lavoratore(n, coda):
    coda.put(calcola(n))

t0 = time.perf_counter()
# Così com'è, il blocco gira su Linux e su Colab: "fork" crea ogni figlio come
# copia del padre, che ha già in memoria la funzione da eseguire. Su macOS e
# Windows il metodo predefinito è un altro, "spawn" (e su Linux, da Python 3.14,
# "forkserver"): il figlio non riceve la copia, e per avere la funzione importa
# il file, cioè ne riesegue le righe dall'inizio. Allora la funzione deve stare
# in un file .py, e le righe che avviano i processi vanno rientrate sotto
# `if __name__ == "__main__":`. Il nome `__name__` lo assegna Python, e vale
# "__main__" solo nel file che hai lanciato, non in un file importato. Senza
# quella riga il figlio riesegue anche l'avvio, Python lo ferma con un errore
# (`RuntimeError`) e i risultati non arrivano.
ctx = mp.get_context("fork")
coda = ctx.Queue()
processi = [ctx.Process(target=lavoratore, args=(n, coda)) for n in CPU]
for p in processi:
    p.start()
# il trattino basso da solo è un nome come un altro, e per convenzione dice
# «questo valore non mi serve»: qui conta solo quante volte girare
# la coda si svuota prima di join(), che aspetta la fine dei figli. Un figlio
# termina solo dopo aver consegnato tutti i suoi dati, e il canale verso il
# padre ne contiene pochi alla volta: con molti dati e nessuno che li legge si
# riempirebbe, e padre e figlio si aspetterebbero a vicenda
risultati = [coda.get() for _ in CPU]
for p in processi:
    p.join()
print(f"CPU, con 4 processi : parete {time.perf_counter() - t0:.2f} s")

if hasattr(sys, "_is_gil_enabled"):     # la domanda esiste da Python 3.13
    print("GIL attivo:", sys._is_gil_enabled())
```

Su una macchina Linux a quattro nuclei che non stia eseguendo altri programmi,
con Python 3.12, l'uscita è simile a questa (da 3.13 esiste
`sys._is_gil_enabled`, e le ultime due righe del programma stampano in più
`GIL attivo: True`):

```text
CPU, in sequenza    : parete 0.26 s | CPU 0.26 s
CPU, con 4 thread   : parete 0.31 s | CPU 0.29 s
attesa, in sequenza : parete 1.00 s | CPU 0.00 s
attesa, con 4 thread: parete 0.25 s | CPU 0.00 s
CPU, con 4 processi : parete 0.12 s
```

I numeri assoluti dipendono dalla macchina, ma la grandezza da guardare è
sempre la stessa: il tempo di parete con quattro thread, confrontato con quello
in sequenza. Sul lavoro di calcolo questo tempo non scende (qui è 0,31 secondi
contro 0,26). Resta all'incirca dov'era e, da un'esecuzione all'altra, oscilla
di qualche centesimo di secondo in più o in meno, perché il passaggio del turno
fra i thread richiede un tempo dello stesso ordine del rumore della misura. [I
quattro thread non lavorano tutti e quattro insieme, ma si
alternano]{.pt-matita}, come impone il GIL.

Sull'attesa, invece, il tempo di parete scende a un quarto, da un secondo tondo
a 0,25, perché durante l'attesa il GIL è rilasciato e i thread non si
ostacolano. Con i processi, infine, accelera anche il calcolo, da 0,26 a 0,12
secondi, nella misura consentita dai nuclei disponibili: per dividere fra i
nuclei un calcolo scritto in Python servono quindi i processi, e non i thread.

L'esperimento vale solo su una macchina scarica. Prima di cominciare conviene
quindi controllare il carico, cioè quanti lavori, in media, usano il processore
o aspettano il turno (lo dicono `uptime` nel terminale e `os.getloadavg()` in
Python, su Linux e macOS): deve stare ben sotto il numero dei nuclei. Un indizio
di carico viene dalla prima riga dell'uscita: se il tempo di parete supera di
molto quello di CPU (qui sono uguali, 0,26 e 0,26), il programma ha passato
parte del tempo in coda dietro ad altri programmi. Questa riga, però, non basta
a escludere il carico, perché un thread solo su quattro nuclei ne risente poco,
mentre l'ultima riga, quella dei processi, ne risente subito. Con la macchina
carica, le altre righe dell'uscita non dicono più niente sul GIL.

Sotto un carico pesante può perfino capitare il risultato opposto, cioè che i
quattro thread finiscano *prima* del thread singolo. Non lavorano in parallelo
(il tempo di CPU resta identico): passano soltanto meno tempo in coda dietro
agli altri programmi. Il sistema operativo, infatti, dà i turni ai singoli
thread, e in genere favorisce chi ha usato meno il processore: quattro thread
che si alternano lo usano poco ciascuno, e aspettano meno di uno solo.
L'effetto è instabile, cioè può comparire in un'esecuzione e non in quella
dopo, ed è un motivo in più per misurare a macchina scarica.

Il tempo di CPU, stampato accanto al tempo di parete, serve a distinguere le
due situazioni in cui il tempo di parete non scende, e va letto con una
cautela. `process_time()` somma il lavoro di tutti i thread, per cui resta
all'incirca uguale sia quando i thread si alternano sia quando lavorano in
parallelo, e da solo non dimostra nulla. Quando il tempo di parete non scende,
però, dice una cosa utile: un tempo di CPU alto vuol dire che si sta calcolando
a turno (il caso del GIL), mentre un tempo di CPU quasi a zero vuol dire che si
sta soltanto aspettando.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il tipo di un valore lo decide il valore stesso, non una tua dichiarazione:
  basta assegnarlo con `=`. I tipi di base sono i numeri interi (`int`), quelli
  con la virgola (`float`), il testo (`str`) e i booleani (`bool`).
- Quattro contenitori bastano per quasi tutto: list (sequenza ordinata, si
  modifica), tuple (sequenza fissa), dict (si cerca per chiave, ad esempio un
  nome o una coppia di nomi), set (senza doppioni). Un dizionario trova il
  valore subito, qualunque sia la sua dimensione; una lista va scorsa
  dall'inizio.
- Alcuni valori si modificano sul posto e altri no: una lista sì, una stringa
  e una tupla no. Da qui vengono quasi tutte le sorprese di chi comincia: due
  nomi possono indicare la stessa lista, e una funzione può modificare la lista
  che le passi. Se vuoi una lista a parte, la copia va chiesta (`a.copy()`).
- I blocchi si delimitano rientrando le righe: `if`/`elif`/`else` servono a
  decidere, `for` e `while` a ripetere. `print` fa comparire un valore sullo
  schermo: senza, il programma calcola ma non mostra niente.
- Una funzione (`def` … `return`) è un gruppo di istruzioni con un nome, da
  riusare; una list comprehension costruisce una lista in una riga; una classe
  è uno stampo per costruire oggetti su misura, ciascuno con i propri dati e le
  proprie azioni.
- Le f-string (`f"{nome} ha {eta} anni"`) inseriscono valori dentro il testo,
  e dopo i due punti si indica l'aspetto che devono avere: `f"{loss:.3f}"`
  mostra tre cifre dopo la virgola.
- Un traceback si legge dal fondo: l'ultima riga dice *che cosa* è successo, e
  risalendo si scopre *dove*. Il paracadute (`try`/`except`) si mette attorno
  alla riga fragile, non attorno a tutto il programma.
- Un decoratore (`@qualcosa`) avvolge una funzione senza modificarla:
  `@cronometra` equivale a `f = cronometra(f)`. `with` fa la stessa cosa su un
  blocco, e garantisce che alla fine tutto torni a posto anche se qualcosa va
  storto.
- Il GIL lascia eseguire istruzioni Python a un thread alla volta: i thread
  aiutano quando il lavoro è *aspettare* (rete, disco), non quando è
  *calcolare*. Per usare più nuclei servono processi, cucine separate che
  però non condividono niente e devono impacchettare e spedirsi tutto
  quello che si scambiano. NumPy e PyTorch, mentre eseguono i calcoli pesanti,
  posano il coltello, e per questo in pratica il problema pesa molto meno di
  quanto sembri.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Python è dinamicamente tipizzato: il tipo non si dichiara, perché appartiene
  al valore e non al nome. I tipi di base sono `int`, `float`, `str`, `bool`.
- Quattro strutture dati bastano per quasi tutto: list (ordinata,
  modificabile), tuple (immutabile), dict (chiave → valore, accesso in media
  $O(1)$ contro l’$O(n)$ della ricerca in lista), set (senza duplicati). Le
  chiavi dei dizionari e gli elementi dei set devono essere *hashable*.
- La mutabilità conta più di quanto sembri: `b = a` dà un secondo nome allo
  stesso oggetto (per copiare servono `a.copy()` o `copy.deepcopy`); il default
  di una funzione è valutato una sola volta, quindi non deve mai essere un
  oggetto mutabile come `acc=[]`; infine `is` chiede «stesso oggetto?», mentre
  `==` chiede «stesso valore?», e l'unico uso di `is` da tenere a memoria è
  `if x is None`.
- I blocchi sono definiti dall’indentazione; `if/elif/else`, `for` e `while`
  bastano per il controllo di flusso.
- Le funzioni (`def` … `return`) e le list comprehension rendono il codice
  conciso; le classi modellano oggetti su misura, con la stessa forma usata da
  scikit-learn e PyTorch.
- Le f-string (`f"{nome} ha {eta} anni"`) inseriscono valori nel testo, con
  il formato dopo i due punti: `f"{loss:.3f}"`.
- Le eccezioni si gestiscono con un `try`/`except` mirato (mai un `except:`
  generico), con `else`/`finally` per il seguito e la pulizia e con `raise`
  per rilanciarle: è lo stile EAFP. Il traceback si legge dall'ultima riga,
  risalendo la catena delle chiamate.
- Un decoratore (`@qualcosa`) avvolge una funzione senza modificarla:
  `@cronometra` equivale a `f = cronometra(f)`. `with` fa la stessa cosa su un
  blocco invece che su una funzione, e garantisce la pulizia anche in caso di
  errore.
- Il GIL lascia eseguire codice Python a un thread alla volta: i thread
  aiutano quando il lavoro è *aspettare* (rete, disco), non quando è
  *calcolare*. Per usare più nuclei servono processi, che però non
  condividono la memoria e devono serializzare ciò che si scambiano;
  `asyncio` è la terza via, con un solo thread che gestisce molte attese.
  NumPy e PyTorch rilasciano il GIL durante i calcoli pesanti, e per questo in
  pratica il GIL pesa molto meno di quanto sembri.
```

`````

Con questi elementi si può già scrivere un programma che fa qualcosa. Resta
da affrontare la quantità dei dati: finché sono cinque numeri in una
lista, il ciclo scritto a mano va benissimo, ma quando diventano un milione non
basta più, e serve un contenitore costruito apposta per tenerli in fila e fare
i calcoli su tutti insieme.
