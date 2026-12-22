---
titolo_ricerca: "Sistemi multi-agente: il costo del coordinamento"
descrizione: "Perché aggiungere agenti non basta: il conto in token, il tetto di
  Amdahl, gli errori che si compongono, quando si guadagna davvero e come si
  fallisce."
---
# Il costo del coordinamento

Nel 1975 Fred Brooks pubblica *The Mythical Man-Month*, il resoconto di ciò che
era andato storto nella costruzione dell'OS/360 alla IBM. La tesi che ha reso
celebre il libro va contro l'intuizione: se un progetto software è già in
ritardo, aggiungere programmatori lo fa ritardare ancora di più. Brooks ne dà
tre ragioni. I nuovi arrivati devono essere istruiti da chi lavora già al
progetto, e il tempo dedicato a istruirli viene tolto proprio a chi lo conosce
meglio. Una parte del lavoro non si può dividere, per quante persone ci si
mettano. Infine i canali di comunicazione da tenere aperti crescono più in
fretta delle persone: due persone hanno un canale solo, tre ne hanno tre,
quattro sei, dieci quarantacinque, e in generale $n$ persone ne hanno
$n(n-1)/2$. Quando le persone raddoppiano, il lavoro utile al massimo
raddoppia, mentre i canali più che quadruplicano. Di conseguenza, superata una
certa soglia, il tempo speso per tenersi aggiornati assorbe tutto il tempo
guadagnato con le persone in più.

Chi fa lavorare insieme più agenti si trova davanti a una crescita della stessa
forma, che però nasce da un'altra causa. Qui a crescere è la conversazione, che
si allunga a ogni intervento e che ogni agente rilegge da capo prima di parlare.
Ciò che l'agente rilegge sono token, cioè i frammenti in cui un modello di
linguaggio scompone il testo prima di elaborarlo. In italiano un token
corrisponde grosso modo a mezza parola (il rapporto preciso dipende da come il
modello divide le parole), e una pagina di quattrocento parole ne contiene
sette o ottocento. I token sono anche l'unità con cui si paga l'uso del
modello: il fornitore li conta e li fattura in due voci separate, i token che
il modello scrive e quelli che gli si fanno leggere.

La {doc}`sezione sulle architetture degli agenti
</Agenti/architetture-e-valutazione>` ha già detto, a parole, che una squadra
di agenti costa più di un agente che lavora da solo, il *solista*, e che
moltiplica i modi di sbagliare. Quell'avvertimento si può tradurre in tre
calcoli, abbastanza semplici da farsi con carta e matita prima di scrivere una
riga di codice.

Le stime di questo genere, approssimative e fatte prima di avere i dati,
portano il nome di Enrico Fermi. Il 16 luglio 1945, durante il test Trinity,
cioè la prima esplosione di una bomba atomica, Fermi lasciò cadere alcuni
pezzetti di carta al passaggio dell'onda d'urto. Osservò di quanto si erano
spostati e ne ricavò a mente la potenza dell'esplosione: una decina di
chilotoni, cioè quanto diecimila tonnellate di tritolo.

Il valore stabilito in seguito è circa il doppio (ventuno chilotoni, e una
rianalisi dei dati pubblicata nel 2021 lo porta a quasi venticinque). Sembra un
errore grosso, ma l'alternativa era non avere alcun numero finché i dati non
fossero stati raccolti e analizzati. Per decidere se un progetto è
ragionevole, sapere subito che l'ordine di grandezza è quello delle diecimila
tonnellate, e non delle dieci, conta più che aspettare mesi la cifra esatta.
Allo stesso modo, prima di formare una squadra di agenti conviene stimare
quanto costerà, di quanto potrà accelerare il lavoro e quanto spesso
sbaglierà.

## Il conto dei token

Lo schema più semplice, quello della conversazione di gruppo di AutoGen
{cite}`wu2024autogen`, è la **trascrizione condivisa**. Tutti gli agenti
scrivono nella stessa trascrizione, cioè nel resoconto scritto della
conversazione, e ognuno, quando tocca a lui, la rilegge dall'inizio prima di
rispondere. È la
scelta più naturale, perché nessuno resta indietro e tutti vedono tutto. La
stessa scelta, però, è anche quella in cui il costo cresce più in fretta del
numero di interventi, per una ragione che riguarda la lunghezza della
trascrizione e non l'intelligenza dei partecipanti.

`````{tab} Elementare

In una chat di gruppo vale una regola: prima di scrivere un messaggio devi
rileggere *tutta* la conversazione dall’inizio. Chi parla per primo legge un
messaggio solo, quello che enuncia il compito. Il secondo ne legge due, il
decimo dieci, il trentaduesimo trentadue. Nessuno scrive messaggi più lunghi
degli altri, eppure la fatica totale di lettura cresce molto più in fretta del
numero di interventi, perché ogni messaggio nuovo dovrà essere riletto da tutti
quelli che parleranno dopo.

Facciamo il conto con otto interventi in tutto. I messaggi letti sono uno più
due più tre, e così via fino a otto, e il modo rapido di sommarli è accoppiare
il primo con l'ultimo: uno più otto fa nove, due più sette fa nove, e così via.
Le coppie che fanno nove sono quattro, quindi la somma è 36. Con trentadue
interventi le coppie diventano sedici, ciascuna vale trentatré, e il totale è
528.

Gli interventi sono diventati quattro volte tanti, i messaggi letti quasi
quindici volte tanti. Questo fattore quindici si forma in due tappe: con sedici
interventi i messaggi letti sono 136, quasi quattro volte 36, e da 136 a 528 si
moltiplicano di nuovo per quasi quattro. In altri termini, ogni volta che gli
interventi raddoppiano, i messaggi da leggere si quadruplicano.

Nel conto completo il moltiplicatore scende da quindici a dieci, perché c'è
anche un cartello da leggere. In cima alla chat è appeso il regolamento, che
dice chi fa che cosa: ciascuno lo rilegge a ogni turno, ma il regolamento non
si allunga mai. Quando a una parte che cresce in fretta se ne somma una che
cresce più piano, il totale cresce, in proporzione, meno della prima.
Supponiamo che il cartello sia lungo quanto quattro messaggi. Con otto
interventi si legge otto volte il cartello, cioè 32 messaggi, che sommati ai 36
di prima fanno 68. Con trentadue interventi il cartello si legge trentadue
volte, cioè 128 messaggi, che sommati ai 528 fanno 656. Il rapporto fra 656 e
68 è quasi dieci, ed è il numero da ricordare.

`````

`````{tab} Superiore

Siano $N$ il numero degli agenti, $R$ il numero delle iterazioni (in ognuna
ciascun agente parla una volta) e $T = N R$ il numero totale di turni. Al turno
$t$ la finestra di chi parla contiene due parti. La prima è il contesto
iniziale, cioè le istruzioni di sistema e la definizione dei ruoli, di
lunghezza $c_0$; la seconda è la trascrizione, cioè il messaggio che enuncia il
compito e i $t-1$ interventi già scritti, in tutto $t$ messaggi di lunghezza
media $\bar{m}$. Il numero di token letti nell'intera conversazione è quindi

$$
\text{token}(T) \;=\; \sum_{t=1}^{T}\left(c_0 + t\,\bar{m}\right)
\;=\; T\,c_0 \;+\; \bar{m}\,\frac{T(T+1)}{2},
$$

dove $c_0$ è la lunghezza del contesto iniziale in token, $\bar{m}$ la
lunghezza media di un messaggio e $T$ il numero di turni. Il primo addendo è
lineare in $T$; il secondo è quadratico e prevale non appena $T\,\bar{m} \gg
c_0$, per cui asintoticamente

$$
\text{token}(T) \;=\; O\!\left(\bar{m}\,T^{2}\right)
\;=\; O\!\left(\bar{m}\,N^{2}R^{2}\right),
$$

perché $T = NR$. Ne seguono due conseguenze. La prima è che l'esponente
riguarda i turni, non gli agenti: un sistema con due agenti molto loquaci può
leggere più token di uno con otto agenti che pronunciano una frase ciascuno. La
seconda è che, poiché $T$ è proporzionale a $N$, il costo *è* comunque
quadratico nel numero di agenti.

Il costo cresce come i canali $n(n-1)/2$ di Brooks, ma per una ragione diversa:
il quadrato deriva dalla rilettura cumulativa di una trascrizione che si
allunga, e non dalle coppie di agenti che comunicano. Per questo la crescita è
quadratica nei turni anche per un solista che lavori abbastanza a lungo. Si
noti anche una differenza di convenzione. Qui la finestra del primo turno
contiene già l'enunciato del compito, mentre nel ragionamento a parole della
sezione sulle architetture degli agenti il primo intervento non rilegge nulla:
la somma è $\sum_{t=0}^{T-1} t$ invece di $\sum_{t=1}^{T} t$, e le due somme
differiscono di $T$ messaggi.

Quel totale conta i token in ingresso, e richiede due precisazioni. La prima
riguarda la fatturazione. I fornitori riusano i calcoli già eseguiti su un
prefisso visto in precedenza e lo fatturano con uno sconto: è il *prompt
caching* della {doc}`sezione sul contesto
</IngegneriaLLM/context-engineering>`. In una trascrizione condivisa quasi
tutto il prefisso di ogni richiesta è già passato dallo stesso agente al suo
turno precedente, e a prezzo pieno restano soprattutto i messaggi arrivati nel
frattempo. Lo sconto abbassa però la costante, non l'esponente, come per
l'agente singolo del {doc}`conto di un compito </Harness/il-conto>`: i token
letti restano $O(\bar{m}\,T^2)$, e non cambiano né la larghezza della finestra
né l'effetto *lost in the middle*.

La seconda precisazione riguarda il costo di calcolo quando il prefisso non
viene riusato. Con l'attenzione piena, il costo di elaborare un contesto di
lunghezza $L$ contiene un termine quadratico in $L$; poiché qui $L$ cresce
linearmente con i turni, quel termine, sommato sull'intera conversazione,
cresce come $T^{3}$.

L'altro regime possibile è il *broadcast*, in cui a ogni iterazione tutti gli
agenti leggono e scrivono contemporaneamente, invece che a turno. Ciascuno
legge l'enunciato del compito e la trascrizione delle iterazioni già concluse,
che cresce di $N\bar{m}$ a ogni iterazione, per un totale di

$$
\text{token}_{\text{broadcast}}(N, R) \;=\; N R\,(c_0 + \bar{m}) \;+\;
N^{2}\,\bar{m}\,\frac{R(R-1)}{2},
$$

cioè lo stesso ordine $O(\bar{m}N^2R^2)$, con la stessa costante nel termine
dominante. La differenza sta in un termine di grado inferiore, e per questo si
nota quando i turni sono pochi e scompare quando crescono.

Ad esempio, con quattro agenti e otto iterazioni ($N = 4$, $R = 8$) il
*broadcast* legge $304.000$ token contro i $328.000$ del regime a turni, il 7%
in meno; con $R = 64$ il rapporto fra i due è già $0{,}99$. Resta minore di uno
per ogni squadra di almeno due agenti, ma si avvicina a uno al crescere dei
turni.

Questa riduzione, però, non viene da una maggiore efficienza: dentro
un'iterazione nessun agente legge gli interventi degli altri. Nel regime a
turni chi parla al turno $t$ ha già davanti tutti i $t-1$ interventi
precedenti, compresi quelli dell'iterazione in corso; nel *broadcast* tutti
leggono la stessa trascrizione, ferma all'iterazione precedente. I token che
mancano dal totale corrispondono a informazione che manca a chi lavora. In
compenso il *broadcast* ha una latenza bassa, $R$ iterazioni invece di $NR$
turni, perché gli interventi di un'iterazione si producono in parallelo; lo
svantaggio è un'iterazione di ritardo nel reagire a ciò che un altro agente ha
appena detto.

`````

Fissiamo dei valori tondi: duemila token di istruzioni iniziali (due o tre
pagine di regole, che ciascuno rilegge identiche a ogni turno), messaggi da
cinquecento token l'uno (mezza paginetta) e otto interventi per agente. Poche
righe di Python sommano i token letti e calcolano anche la larghezza della
finestra di contesto all'ultimo turno, cioè il testo che ha davanti chi parla
per ultimo:

```python
# Costo in token di una conversazione a trascrizione condivisa:
# a ogni turno chi parla rilegge tutto cio' che e' stato detto finora.

def token_letti(turni, contesto_iniziale, messaggio_medio):
    """Token in ingresso sommati su tutti i turni: al turno t la finestra
    contiene il contesto iniziale piu' i t messaggi in trascrizione
    (l'enunciato del compito e i t-1 interventi precedenti)."""
    return sum(contesto_iniziale + t * messaggio_medio
               for t in range(1, turni + 1))


c0 = 2000   # istruzioni di sistema e definizione dei ruoli
m = 500     # lunghezza media di un messaggio
iterazioni = 8   # in ognuna ogni agente parla una volta

base = token_letti(iterazioni, c0, m)  # un agente solo: il termine di paragone

print("agenti  turni  token letti  finestra finale  costo")
for agenti in (1, 2, 4, 8):
    turni = agenti * iterazioni
    letti = token_letti(turni, c0, m)
    finestra = c0 + turni * m    # quanto e' larga la finestra all'ultimo turno
    print(f"{agenti:6d} {turni:6d} {letti:12,d} {finestra:16,d} {letti / base:6.1f}x")
```

```text
agenti  turni  token letti  finestra finale  costo
     1      8       34,000            6,000    1.0x
     2     16      100,000           10,000    2.9x
     4     32      328,000           18,000    9.6x
     8     64    1,168,000           34,000   34.4x
```

La riga da tenere a mente è la terza. Quattro agenti che si parlano per otto
iterazioni leggono 328.000 token, contro i 34.000 di un solista che lavora per
otto turni: [non quattro volte tanto, ma quasi dieci volte tanto]{.pt-matita}.
I token *scritti*, invece, sono esattamente quattro volte tanti: 32 turni da
500 token fanno 16.000, contro gli 8 da 500 del solista, cioè 4.000. Tutta la
differenza sta nella lettura, la parte del costo che nessuno guarda perché non
produce niente di visibile.

Il totale nasconde un secondo effetto, più insidioso. All'ultimo turno la
finestra di chi parla contiene 18.000 token, 16.000 dei quali sono
conversazione già avvenuta, e l'informazione decisiva (una decisione presa al
decimo turno, un vincolo enunciato al terzo) resta sepolta in mezzo a questo
testo. È la posizione più sfavorevole per l'effetto *lost in the middle*
{cite}`liu2024lost`, già incontrato nel {doc}`context engineering
</IngegneriaLLM/context-engineering>`. Nei compiti di recupero e di risposta a
domande su più documenti l'accuratezza è più alta quando l'informazione si
trova all'inizio o alla fine del contesto, e scende quando si trova nel mezzo,
in misura diversa da un modello all'altro. Una trascrizione condivisa, oltre a
essere costosa, è anche il posto peggiore in cui mettere qualcosa che deve
essere ricordato.

## Il tetto di Amdahl

Il costo, però, è soltanto un lato della questione. L'altro è il guadagno, e
anche il guadagno ha un limite da cui non si sfugge. Nel 1967 Gene Amdahl,
l'architetto del System/360 di IBM, presentò a un convegno tre pagine scritte
per moderare gli entusiasmi verso i calcolatori a più processori. Sosteneva che
una parte del lavoro resta comunque sequenziale, e che già quella parte basta a
porre un tetto. L'argomento era esposto a parole: la formula che oggi porta il
suo nome è stata ricavata da quelle pagine dai commentatori successivi, e vale
per qualunque lavoro si provi a dividere fra più esecutori, che siano
processori, persone o agenti.

Il tetto dipende dalla parte del lavoro che *non si può* dividere, e non si
alza aggiungendo esecutori. In una squadra di agenti questa parte è facile da
riconoscere: qualcuno deve stabilire il piano prima che gli altri comincino, e
qualcuno deve ricomporre i risultati quando gli altri hanno finito. Il piano e
la sintesi sono i colli di bottiglia all'ingresso e all'uscita del lavoro.

`````{tab} Elementare

Un rapporto da consegnare richiede dieci ore di lavoro. Tre di quelle ore non
si possono dividere con nessuno: un'ora all'inizio per decidere la scaletta
(finché non c'è, nessuno può scrivere il proprio capitolo) e due ore alla fine
per rileggere tutto e uniformare il tono. Le altre sette ore servono a scrivere
i capitoli, e queste sì si possono distribuire fra più persone. Il rapporto,
però, resta sempre lo stesso: se si assumono altre persone, non diventa più
lungo.

Con quattro persone le sette ore di scrittura diventano un'ora e tre quarti, e
il lavoro dura tre ore più un'ora e tre quarti, cioè quattro ore e tre quarti.
Per sapere quante volte si è andati più veloci si divide dieci per quattro e
tre quarti: poco più di due volte, non quattro.

Con otto persone la scrittura scende a poco meno di un'ora, e il lavoro dura
tre ore e cinquantadue minuti e mezzo: si va poco più di due volte e mezzo più
veloci. Le quattro persone assunte in più hanno aggiunto appena mezza volta
alla velocità, mentre le prime tre, affiancate a chi lavorava da solo, ne
avevano aggiunta una intera. Per quante persone si assumano, le tre ore di
scaletta e di rilettura restano: il rapporto non si chiude in meno di tre ore,
cioè non si va più di tre volte e un terzo più veloci, nemmeno con un milione
di persone.

In realtà quel tetto non si raggiunge, perché finora si è supposto che chi si
aggiunge non pesi su chi c'era già. Invece ogni nuovo arrivato va messo al
corrente, fa domande e aspetta risposte: supponiamo che ogni arrivo tolga al
gruppo dodici minuti. Allora le quattro persone finiscono in cinque ore e
ventuno minuti, le otto in cinque ore e sedici, e le sedici in sei ore e
ventisei, cioè peggio delle quattro. Molto prima del tetto c'è un
numero di collaboratori oltre il quale assumere allunga il lavoro invece di
accorciarlo: in questo esempio è sei, e con sei persone il rapporto è pronto in
cinque ore e dieci minuti.

`````

`````{tab} Superiore

Sia $s \in [0,1]$ la frazione intrinsecamente seriale del lavoro, cioè quella
che un solo esecutore deve svolgere indipendentemente da quanti esecutori ci
siano, e sia $1-s$ la frazione parallelizzabile. La legge poggia su un'ipotesi
implicita, che è anche quella violata più spesso: il problema ha dimensione
fissa, cioè lo stesso lavoro viene diviso fra più esecutori, senza che se ne
faccia di più. Normalizzando a 1 il tempo del singolo esecutore, con $N$
esecutori il tempo è $s + (1-s)/N$ e l'accelerazione vale

$$
S(N) \;=\; \frac{1}{\,s + \dfrac{1-s}{N}\,},
\qquad
\lim_{N \to \infty} S(N) \;=\; \frac{1}{s},
$$

dove $S(N)$ è il rapporto fra il tempo impiegato da un esecutore e quello
impiegato da $N$ esecutori. La formula è la legge di Amdahl
{cite}`amdahl1967validity`, la stessa del {doc}`capitolo sulle GPU
</GPU/overview>`, dove è scritta in funzione della frazione parallela
$p = 1-s$ invece che di quella seriale. Il tetto vale $1/s$ e non dipende da
$N$: con $s = 0{,}3$ nessun numero di agenti porta oltre $3{,}33\times$, e
l'accelerazione si avvicina al tetto sempre più lentamente:

| $N$ | 1 | 2 | 4 | 8 | 16 | $\infty$ |
|---|---|---|---|---|---|---|
| $S(N)$ | $1{,}00$ | $1{,}54$ | $2{,}11$ | $2{,}58$ | $2{,}91$ | $3{,}33$ |

Per raggiungere il $90\%$ del tetto servono $N = 21$ agenti, e per raggiungere
il tetto ne servirebbero infiniti. Questa curva è un limite superiore
ottimistico, perché assume che il coordinamento non costi nulla, mentre il
calcolo dei token ha appena mostrato il contrario. Aggiungiamo allora una
**penale di coordinamento** lineare, cioè un tempo $\kappa(N-1)$ che cresce in
proporzione agli agenti aggiunti, perché si suppone che tenere al corrente
ciascuno di essi costi alla squadra sempre lo stesso tempo. Il tempo diventa
$s + (1-s)/N + \kappa(N-1)$, e la curva non si limita ad appiattirsi ma torna a
scendere; il numero ottimo di agenti si trova annullando la derivata,

$$
N^{*} \;=\; \sqrt{\frac{1-s}{\kappa}},
$$

dove $\kappa$ è il costo di sincronizzazione di ogni agente aggiunto, misurato
nella stessa unità del tempo totale.

Con $s = 0{,}3$ e $\kappa = 0{,}02$, cioè se ogni agente in più aggiunge un
tempo di coordinamento pari al $2\%$ del tempo originario, si ottiene
$N^{*} = \sqrt{35} \approx 5{,}9$. L'ottimo è a sei agenti, con
un'accelerazione massima di $1{,}94\times$ (contro un tetto di Amdahl di
$3{,}33$), e con sedici agenti l'accelerazione è già scesa a $1{,}55\times$,
meno che con quattro. Per questo il numero che conta è il punto di massimo
della curva, e non il tetto.

Una penale lineare è peraltro un'ipotesi favorevole: se il costo di
coordinamento cresce con il quadrato del numero di agenti, come suggerisce il
calcolo dei token, il massimo si sposta ancora più a sinistra.

`````

La conseguenza pratica è una sola: [si aggiungono agenti finché la parte
divisibile del lavoro lo giustifica, e poi ci si ferma]{.pt-matita}. Non basta
chiedersi se un altro agente avrebbe qualcosa da fare, perché la risposta è
quasi sempre sì: bisogna chiedersi quanto vale l’*ultimo* agente aggiunto,
rispetto a quello che costa. Oltre un certo numero, infatti, ogni agente in più
rallenta la squadra.

Applicati alla stessa squadra, i due risultati si possono affiancare. Con la
stessa frazione seriale di prima, tre parti su dieci del lavoro, passare da
quattro a otto agenti porta l'accelerazione da 2,11 a 2,58 volte, cioè la
aumenta del 22%. Nello stesso passaggio i token letti con una trascrizione
condivisa salgono da 328.000 a 1.168.000, cioè diventano 3,6 volte tanti. E
quel 22% è ancora una stima favorevole, perché è il guadagno che si otterrebbe
se coordinarsi non costasse niente: se si conta anche il tempo che ogni nuovo
arrivato fa perdere agli altri, gli otto agenti non guadagnano quasi più nulla
rispetto ai quattro.

Esiste anche il caso opposto: centinaia di partecipanti molto semplici, che
non hanno quasi bisogno di essere coordinati. Sono gli sciami, trattati nella
{doc}`sezione su sciami e simulazioni
</SistemiMultiAgente/sciami-e-simulazioni>`.

## Gli errori si compongono

Il terzo calcolo, il più semplice dei tre, spiega perché le catene lunghe di
agenti falliscono. Se un lavoro passa di mano in mano, e ogni passaggio riesce
o fallisce indipendentemente dagli altri, l'affidabilità dell'insieme è molto
più bassa di quella dei singoli passaggi, perché il lavoro arriva in fondo
soltanto se riescono tutti.

`````{tab} Elementare

Succede come nel gioco del telefono senza fili, in cui ogni bambino ripete al
vicino la frase che ha sentito. Supponiamo che ogni bambino sia bravissimo e
ripeta la frase esatta novantacinque volte su cento: sembra una squadra molto
affidabile.

Perché la frase arrivi intatta in fondo, però, devono riuscire *tutti* i
passaggi, uno dopo l'altro. Prendiamo due passaggi: il primo riesce 95 volte su
100, e di quelle 95 il secondo ne rovina 5 su 100, per cui ne restano poco più
di 90. Ogni passaggio toglie la sua parte a ciò che è arrivato fino a lì, e per
questo bisogna moltiplicare fra loro tanti «novantacinque su cento» quanti sono
i passaggi. Con dieci passaggi la frase arriva intatta sessanta volte su cento,
con venti trentasei volte, cioè poco più di tre volte su dieci. Nessun bambino
è diventato meno bravo: è soltanto la fila che si è allungata.

Letto al contrario, il risultato è scoraggiante. Perché una fila di venti
passaggi riesca nove volte su dieci, ogni bambino dovrebbe sbagliare meno di
sei volte su mille, un livello difficilissimo da raggiungere nei compiti in cui
non esiste una sola risposta prevista in anticipo.

Ora mettiamo un arbitro a ogni passaggio. L'arbitro non sa quale sia la frase
giusta, ma sa dire se quella che ha appena sentito ha senso, e quando non ce
l'ha fa ripetere il passaggio. Non deve nemmeno essere infallibile: supponiamo
che, su dieci frasi cambiate, se ne accorga otto volte. Con questo aiuto la
fila di venti passaggi torna a riuscire otto volte su dieci, invece di tre.

Anche un arbitro solo, messo a metà della fila, recupera una parte del
guadagno. Il guadagno è la distanza fra le tre volte su dieci della fila senza
arbitri e le otto della fila con un arbitro a ogni passaggio. Dopo dieci
passaggi la
frase è rovinata quattro volte su dieci. L'arbitro se ne accorge in otto casi su
dieci e fa rifare la prima metà della fila, e supponiamo che la seconda volta
vada bene: la frase rovinata passa oltre l'arbitro meno di una volta su dieci.
La seconda metà della fila la rovina ancora quattro volte su dieci, e alla fine
la frase arriva intatta poco più di cinque volte su dieci invece di tre. Un
arbitro solo recupera così poco più di quattro decimi del guadagno. Se invece
anche la prima metà rifatta riesce soltanto sei volte su dieci, come la prima
volta, la fila riesce meno di cinque volte su dieci, e l'arbitro solo recupera
circa un quarto del guadagno.

L'arbitro, però, ha due limiti. Il primo è che un arbitro che dicesse «ripeti»
a chiunque non lascerebbe passare nessun errore, ma non farebbe arrivare in
fondo nemmeno una frase giusta: il valore di un arbitro dipende anche da quante
volte ferma chi aveva ragione. Il secondo è che spesso il bambino a cui fai
ripetere la frase rifà lo stesso errore, perché aveva sentito male la parola
fin dall'inizio; per questo il guadagno reale è un po’ minore di quello che
promette la moltiplicazione.

`````

`````{tab} Superiore

Sia $p$ la probabilità che un singolo passo sia corretto, e supponiamo che gli
$n$ passi siano indipendenti. La probabilità che l'intera catena sia corretta
vale

$$
P(\text{catena corretta}) \;=\; p^{\,n},
$$

che decresce in modo geometrico. Si noti la convenzione: nel capitolo sugli
Agenti e nella sezione sul loop engineering la stessa lettera indicava la
probabilità di *sbagliare* un passo, e la formula compariva nella forma
$(1-p)^n$. La legge è la stessa, espressa con la probabilità complementare.
Con $p = 0{,}95$ si ottiene

$$
p^{10} = 0{,}599, \qquad p^{20} = 0{,}358.
$$

In altri termini, dieci passi portano l'affidabilità dal $95\%$ di partenza al
$60\%$, e venti a poco più di un terzo, cioè a un sistema che fallisce due
volte su tre. Invertendo la formula, per garantire $p^{20} \ge 0{,}90$
servirebbe $p \ge 0{,}90^{1/20} \approx 0{,}9947$, cioè al massimo poco più di
cinque errori ogni mille passi. Un requisito del genere si può garantire su
operazioni semplici e ben specificate, ma difficilmente sui passi di un compito
aperto, in cui ogni passo è una decisione. Questa, più che l'incapacità dei
singoli agenti, è la ragione strutturale per cui le pipeline lunghe falliscono:
l'affidabilità non si somma, si moltiplica.

La stessa formula indica però anche un rimedio che non richiede di cambiare
modello. Se un
controllo intercetta una frazione $r$ degli errori (il *recall* del
verificatore), e il passo intercettato, una volta rifatto, riesce con
probabilità $q$, la probabilità che alla fine il passo sia corretto sale a

$$
p' \;=\; p + (1-p)\,r\,q,
$$

dove $1-p$ è la probabilità che il passo sia sbagliato, $r$ quella che il
controllo se ne accorga e $q$ quella che il passo rifatto sia corretto.

Si osservi che cosa misura $p'$. Intercettare un errore non equivale a
correggerlo, e la formula considera recuperato soltanto l'errore intercettato
*e* poi rifatto correttamente. Con $q = 1$ si ritrova la forma più comune,
$p' = 1 - (1-p)(1-r)$, che però, presa da sola, considera buono anche l'errore
soltanto segnalato. Nella pratica la distinzione che conta è quella fra il
fallimento silenzioso, che si propaga presentandosi come un dato di partenza
affidabile, e il fallimento segnalato, che invece si può recuperare.

Con $p = 0{,}95$, un verificatore che intercetta l’$80\%$ degli errori e
rifacimenti sempre riusciti, si ottiene $p' = 0{,}99$, e su venti passi
$0{,}99^{20} = 0{,}818$ invece di $0{,}358$. Le catene che falliscono passano
da due su tre a una su cinque, cambiando non il modello, ma soltanto i
controlli che lo circondano. Se però il rifacimento riesce soltanto sei volte
su dieci, cioè $q = 0{,}6$, si ha $p' = 0{,}974$ e $p'^{20} = 0{,}59$: il
verificatore recupera ancora molto, ma circa la metà del salto promesso dalla
forma con $q = 1$.

Restano tre avvertenze. La prima è che $r$ da solo non basta a caratterizzare
un verificatore, come mostra il caso estremo. Con $r = 1$ e $q = 1$ la formula
dà $p' = 1$, cioè una catena lunga a piacere che non fallisce mai, qualunque
sia la qualità dei passi. Eppure lo stesso valore $r =
1$ si ottiene anche con il controllo degenere che rifiuta tutto, e che non
verifica niente.

Alla formula manca il tasso di falso allarme, $P(\text{rifiuto} \mid
\text{passo corretto})$. Sotto l'ipotesi appena dichiarata, che il passo
intercettato venga rifatto, ogni falso allarme è un passo rifatto inutilmente,
che si aggiunge ai rifacimenti dovuti agli errori intercettati, in media
$(1-p)\,r$ per passo: senza il tasso di falso allarme non si sa quanto costano
i controlli. Un verificatore si valuta quindi con due numeri. I cataloghi dei
fallimenti reali ne guardano per lo più uno solo, quello del critico che
approva troppo; il critico che boccia troppo è altrettanto reale, ma nel
calcolo non compare mai.

La seconda avvertenza è che il calcolo presuppone un controllo indipendente da
chi produce, e su questo punto un autocontrollo non vale nulla. La terza è che
i tentativi successivi a un rifiuto non sono indipendenti fra loro, perché un
modello che sbaglia tende a ripetere lo stesso ragionamento: contarli come
prove indipendenti porta a sovrastimare il guadagno.

`````

Il verificatore che serve esiste già, e non va reinventato: è un controllo
esterno, che sullo stesso caso dà sempre la stessa risposta e non si lascia
convincere dal modo in cui il caso gli viene raccontato. Non ha bisogno di
conoscere la risposta giusta: gli basta riconoscere una risposta che non regge.
Ne sono esempi un programma di prova che, eseguito, passa o non passa, un
calcolo che deve tornare, un modulo che deve avere tutte le caselle compilate.
Nella sezione sul {doc}`loop engineering </IngegneriaLLM/loop-engineering>`
questo controllo si chiama cancello di verifica (in inglese *validation gate*),
e il nome ne dice la funzione: chi non è in regola non passa.

I calcoli sul costo del coordinamento spiegano perché [il cancello è
l'elemento su cui si regge tutta la catena]{.pt-matita}. Senza il cancello,
ogni passaggio in più porta via la stessa frazione di ciò che è arrivato fino a
lì, e le perdite si compongono: dopo $n$ passaggi resta $p^n$, che scende verso
zero senza mai fermarsi. Con il cancello la frazione persa a ogni passaggio
diventa piccola, e l'affidabilità cala molto più lentamente man mano che la
catena si allunga.

## Quando si guadagna davvero

Fatti i tre calcoli, resta la domanda utile: esiste un caso in cui la squadra
batte il solista? Ne esistono almeno tre che le formule appena viste
permettono di valutare. Un quarto lo ha già mostrato la squadra del file di
vendite, in cui soltanto il coordinatore può eseguire codice sulla macchina
vera: separare i permessi fra gli agenti è una ragione di
sicurezza per dividere il lavoro, e nessuno dei tre calcoli la misura.

Il primo caso è quello di un compito che si decompone. Se il lavoro si divide
in parti quasi indipendenti (analizzare cinquanta documenti, provare otto
ipotesi diverse, tradurre venti capitoli), la parte indivisibile è
piccolissima, e il tetto di Amdahl è molto alto.

Il caso più favorevole di tutti si ha quando, aggiungendo agenti, si analizzano
*più* documenti, invece di analizzare gli stessi in meno tempo. Allora il
riferimento giusto non è più la legge di Amdahl, che suppone un lavoro di
dimensione fissa, ma quella di Gustafson {cite}`gustafson1988reevaluating`,
detta della **scalabilità debole** (*weak scaling*). Se la parte divisibile
cresce con il numero degli esecutori e quella seriale no, con una frazione
seriale $s$ misurata sul tempo del lavoro parallelo l'accelerazione vale $s +
(1-s)N$, e non ha tetto. Una vera decomposizione si riconosce da un criterio
preciso: le parti non devono scambiarsi informazioni *durante* il lavoro, ma
solo alla fine. Se invece le parti devono consultarsi di continuo, quella non è
una decomposizione, ma la trascrizione condivisa del calcolo dei token sotto un
altro nome, e il costo è quello già calcolato.

Il secondo caso si presenta quando serve un giudizio indipendente da chi ha
prodotto il lavoro. Qui il valore aggiunto sta tutto nell'indipendenza, perché
chi ha scritto il codice ha già deciso, mentre lo scriveva, che è giusto. A
questo serve separare chi produce da chi controlla (nel loop engineering,
*maker* e *checker*), e il guadagno si può esprimere in numeri.

`````{tab} Elementare

Rileggere il proprio tema serve meno che farlo rileggere a un compagno. Quando
ti rileggi, gli errori che non hai visto mentre scrivevi continui a non
vederli, perché sono proprio le cose che, scrivendo, avevi già deciso che
andavano bene. Un compagno che non sa che cosa avevi in testa, invece, li vede.

Mettiamo dei numeri, scelti per fissare le idee e non misurati sul campo.
Supponiamo che chi lavora sbagli cinque volte su cento. Se poi si rilegge da
solo, si accorge dell'errore una volta su dieci: nove errori su dieci gli
sfuggono e arrivano in fondo, e dei cinque su cento ne restano quattro e mezzo.
Se invece a rileggere è un altro, che parte dal risultato e non conosce il
ragionamento che c'è dietro, gli errori che sfuggono sono tre su dieci invece
di nove: in fondo ne arriva uno e mezzo su cento, cioè tre volte meno. Chi
scrive è lo stesso ed è ugualmente bravo, e anche il numero dei controlli è lo
stesso: cambia soltanto chi controlla.

Il vantaggio, più che dall'avere due teste, viene dal fatto che [chi controlla
non sa come è stato fatto il lavoro]{.pt-matita}. Se al controllore si passa
tutto il ragionamento di chi ha scritto, il controllore sa le stesse cose, e il
vantaggio sparisce insieme alla sua ignoranza. E un limite resta anche con il
compagno più ignaro: se ha studiato sugli stessi appunti, gli errori che vengono
da quegli appunti non li vede nemmeno lui.

`````

`````{tab} Superiore

Sia $P(E)$ la probabilità che il produttore sbagli e $P(M \mid E)$ la
probabilità che il controllo non se ne accorga, *dato che* l'errore c'è. Un
errore arriva allora in fondo con probabilità $P(E)\,P(M \mid E)$. Poniamo
$P(E) = 0{,}05$ e, per fissare le idee, consideriamo un autocontrollo che si
accorge del proprio errore una volta su dieci ($P(M \mid E) \approx 0{,}9$):
lascia passare il $4{,}5\%$. Un critico con un contesto pulito e criteri propri
scende a $P(M \mid E) \approx 0{,}3$ e lascia passare l’$1{,}5\%$, cioè fa tre
volte meglio a parità di modello. Le due stime sono plausibili, ma non
misurate; ciò che conta è il verso della disuguaglianza, che non dipende dai
valori precisi. [Tutto il valore del secondo agente sta in quel contesto
separato]{.pt-matita}, e sparisce se gli si passa la trascrizione del primo,
perché a quel punto i due contesti tornano a coincidere.

Il contesto separato elimina però soltanto la correlazione che deriva dal
contesto, e non quella che deriva dai pesi. Se produttore e controllore sono lo
stesso modello, gli errori che nascono da una lacuna del modello restano comuni
ai due, e $P(M \mid E)$ non scende sotto la quota di quegli errori, come avverte
anche la {doc}`sezione sul loop engineering
</IngegneriaLLM/loop-engineering>`. Per abbassarla serve un controllore basato
su un altro modello, oppure un controllo che non sia un modello: un test, un
tipo, un vincolo.

`````

Il terzo caso riguarda lavori diversi i cui contesti sono in conflitto. Qui il
sistema multi-agente serve a gestire il contesto, prima ancora che ad
aggiungere capacità.

`````{tab} Elementare

Prova a seguire due pratiche diverse sulla stessa scrivania, con le carte di
entrambe mescolate. Sei intelligente quanto prima, ma ogni volta che cerchi un
foglio ne trovi tre dell'altra pratica, e ogni tanto scrivi in un documento
un'informazione che riguardava l'altra. Con due scrivanie, una per pratica, il
problema si risolve senza che nessuno diventi più bravo.

Con gli agenti succede lo stesso, per una ragione precisa. Il testo che finisce
nella finestra di contesto (la scrivania del modello, cioè tutto ciò che il
modello rilegge prima di rispondere) continua a influenzare le risposte
successive, anche quando si è rivelato sbagliato. Un'ipotesi tentata e
abbandonata al terzo turno resta scritta lì, e al ventesimo turno spinge ancora
la risposta nella sua direzione. Dare a ogni agente una finestra pulita, con il
solo pezzo di lavoro che gli spetta, serve ad avere scrivanie separate, più che
cervelli in più.

Con scrivanie separate, inoltre, si legge molto meno. Nella chat di gruppo
ognuno rilegge le carte di tutti, e il tempo di lettura si accumula; qui invece
nessuno apre la pratica dell'altro, e quattro scrivanie costano quattro volte
una scrivania sola, non dieci. Ogni pila di carte resta più bassa, e i fogli
che servono rischiano meno di finire sepolti in mezzo agli altri.

C'è però uno svantaggio. Chi lavora a una scrivania non sa che cosa è
successo all'altra, e le poche informazioni che devono passare da una scrivania
all'altra vanno scelte a mano, una per una. Se nessuno porta di là
un'informazione, chi lavora all'altra scrivania non la saprà mai.

`````

`````{tab} Superiore

L'argomento si ricava dal calcolo dei token, applicato al caso opposto.
Consideriamo $N$ agenti a contesti separati, ciascuno con la propria finestra e
senza trascrizione condivisa: soltanto una sintesi attraversa il confine, alla
fine del lavoro. Il costo totale è allora $N$ volte quello di un agente
singolo:

$$
\text{token}_{\text{separati}}(N, R)
\;=\; N\left[R\,c_0 + \bar{m}\,\frac{R(R+1)}{2}\right]
\;=\; O(N R^{2}),
$$

cioè lineare in $N$ anziché quadratico. Con i numeri di prima ($N = 4$,
$R = 8$, $c_0 = 2000$, $\bar{m} = 500$) si passa da $328.000$ token a
$4 \times 34.000 = 136.000$, un totale quasi due volte e mezzo più piccolo. Il
rapporto rispetto all'agente singolo torna a essere esattamente $4\times$, il
valore che l'intuizione si aspettava fin dall'inizio. Inoltre la finestra
massima scende da $18.000$ a $6.000$ token, cioè diventa tre volte più
stretta, e questo attenua l'effetto *lost in the middle* senza però
eliminarlo, perché lo si osserva anche su contesti di poche migliaia di token.

In generale è la topologia a determinare l'esponente: la stessa squadra di $N$
agenti ha un costo $O(N^2R^2)$ se tutti leggono tutto, e $O(NR^2)$ se ciascuno
legge solo il proprio contesto. La differenza dipende da chi parla con chi, e
non dal modello. Lo svantaggio è che gli agenti sanno meno l'uno dell'altro, e
le informazioni che devono attraversare il confine vanno scelte a mano: è il
compromesso che la sezione sulle topologie tratta per esteso.

`````

## Come falliscono

Sapere che un sistema multi-agente può fallire non serve a niente, mentre è
utile sapere *in quali modi* fallisce, perché ogni modo richiede una
contromisura diversa. Il lavoro di riferimento è quello di Cemri e colleghi
{cite}`cemri2025why`, che invece di raccogliere aneddoti hanno letto
dall'inizio alla fine le trascrizioni di sistemi multi-agente al lavoro, cioè
la registrazione completa di ciò che gli agenti si erano detti e avevano fatto.

Il lavoro si è svolto in due fasi. Nella prima, sei esperti hanno letto
centocinquanta trascrizioni prodotte con cinque framework diffusi, cioè cinque
delle librerie con cui queste squadre si costruiscono, e ne hanno ricavato un
catalogo dei modi di fallire. Hanno poi misurato se il catalogo veniva
applicato allo stesso modo da persone diverse: tre di loro hanno classificato
in modo indipendente quindici trascrizioni, cinque per volta, correggendo il
catalogo finché non si sono trovati quasi sempre d'accordo. L'indice di accordo
che si usa in questi casi, il kappa di Cohen, nelle ultime tornate vale in
media 0,88, dove 1 indica l'accordo perfetto e 0 l'accordo che si otterrebbe
per caso.

Nella seconda fase il catalogo è stato affidato a un modello di linguaggio,
verificato prima sui casi già giudicati dagli esperti (accordo 0,77), che ha
poi classificato 1.642 trascrizioni di sette framework. Il catalogo si chiama
**MAST** ed è una *tassonomia*, cioè una classificazione ordinata, dei
fallimenti dei sistemi multi-agente: quattordici modi ricorrenti, raggruppati
in tre famiglie. Sono le famiglie la parte da ricordare, perché indicano *dove*
guardare.

La prima famiglia riguarda le **specifiche e il progetto del sistema**. Ne sono
esempi l'agente che non rispetta un vincolo posto dal compito, quello che esce
dal ruolo assegnato, quello che ripete un passo già fatto o quello che non
riconosce la condizione in cui deve fermarsi. Il tratto comune è che il
difetto non dipende soltanto dal modello, ma anche da come la squadra è stata
costruita: dai ruoli, dal flusso di lavoro e da ciò che è stato scritto, o non
scritto, all'inizio. È la più numerosa delle tre famiglie, con il 44,2% dei
fallimenti classificati, ed è anche la meno spettacolare.

La seconda famiglia è il **disallineamento fra agenti**. Ogni agente ha una sua
idea di come stanno le cose, le idee dei diversi agenti si allontanano, e
nessuno se ne accorge perché la conversazione resta perfettamente fluente.
Appartengono a questa famiglia l'agente che ignora ciò che gli è stato appena
detto, quello che procede su una richiesta ambigua senza chiedere chiarimenti,
quello che trattiene un'informazione utile agli altri, e la conversazione che
scivola su un compito diverso senza che nessuno lo dichiari. [È la famiglia più
insidiosa, perché non produce sintomi visibili]{.pt-matita}: due agenti in
disaccordo su ciò che stanno facendo continuano a scriversi fino in fondo
messaggi cortesi e ben formati. Questa famiglia raccoglie il 32,3% dei
fallimenti.

La terza famiglia riguarda la **verifica e la terminazione**, cioè il momento in
cui il sistema decide di aver finito, e raccoglie il 23,5% dei fallimenti. Il
sistema si ferma troppo presto, oppure la verifica manca del tutto, oppure c'è
ma è inadeguata: il critico approva perché non ha modo di provare il risultato,
e il suo verdetto aggiunge una firma invece di aggiungere informazione. Qui
ritorna, osservato sui sistemi reali, il calcolo sugli errori che si
compongono: un controllo che non intercetta quasi nessun errore lascia la
catena dov'era, ed è soltanto un controllo di facciata.

Le tre famiglie richiedono interventi diversi. Contro la prima si scrivono
specifiche più precise: i ruoli, le condizioni di arresto, chi ha l'ultima
parola. Contro la seconda si rende esplicito lo stato condiviso invece di
lasciarlo implicito nella conversazione, cioè si annota, in un posto che tutti
leggono, che cosa è stato deciso e che cosa resta da fare. È il compito dei
protocolli e dei meccanismi di consenso, a cui è dedicata la sezione su
{doc}`protocolli e consenso </SistemiMultiAgente/protocolli-e-consenso>`.

Per la seconda famiglia, però, gli autori avvertono che protocolli e formati
comuni non bastano. Questi uniformano i messaggi fra agenti di fornitori
diversi, ma l'errore compare anche fra agenti dello stesso framework, che si
scrivono in linguaggio naturale. Per questo il rimedio dipende in parte dal
modello, cioè dalla sua capacità di rappresentarsi ciò che sa e ciò che serve
all'altro agente.

Contro la terza famiglia si dà al verificatore un criterio che possa
applicare. Gli autori hanno provato questi interventi su ChatDev, una squadra
che simula una piccola azienda di programmazione, con lo stesso modello e su
trentadue compiti. Ruoli scritti meglio, con l'ultima parola a chi spetta,
portano i compiti riusciti dal 25% al 34,4%, e una verifica dell'obiettivo
prima della chiusura li porta al 40,6%: gli interventi aiutano molto, ma non
bastano.

## La regola prudente

Il capitolo sugli Agenti si chiudeva con una regola da rendere verificabile: si
aggiunge un ruolo solo quando risolve un problema reale, cioè un problema che
un agente singolo non risolveva. Nella versione operativa la regola ha quattro
clausole.

La prima clausola chiede che il problema sia documentato, e non intuito: prima
di aggiungere il critico bisogna poter mostrare i casi in cui il solista
sbagliava e il critico avrebbe intercettato l'errore. Se quei casi non si
trovano fra le trascrizioni del lavoro che il sistema ha già svolto, il nuovo
ruolo sta risolvendo un problema immaginario.

La seconda riguarda il termine di paragone, che deve essere un singolo agente
ben progettato. È la clausola trascurata più spesso, e senza di essa qualunque
architettura vince il confronto. Un solista con un buon foglio di istruzioni,
gli strumenti giusti e un cancello di verifica è un avversario ben diverso da
un solista improvvisato, e il confronto va fatto contro il primo. Il lavoro sui
fallimenti reali si apre proprio con questa constatazione. Sulle prove di
confronto più diffuse il guadagno delle squadre rispetto ai sistemi con un solo
agente è spesso minimo, perfino rispetto a un termine di paragone elementare:
chiedere più volte la stessa cosa allo stesso modello e tenere la risposta
migliore secondo un verificatore {cite}`cemri2025why`. La
letteratura su questo tema, del resto, è giovane, e ancora lontana da un
verdetto netto {cite}`xi2023rise`.

La terza aggiunge che il confronto va fatto a parità di budget. Se la squadra
consuma 328.000 token, il termine di paragone onesto non è il solista da
34.000, ma il solista a cui si danno gli stessi 328.000. Questi token si
possono spendere ponendogli molte volte la stessa domanda e tenendo la risposta
più frequente, lasciandolo ragionare più a lungo o concedendogli più tentativi
contro il cancello di verifica. Nei confronti fatti in questo modo, i dibattiti
fra più agenti non battono in modo affidabile strategie più semplici basate
sullo stesso modello, come la scelta della risposta più frequente fra più
ragionamenti campionati {cite}`smit2024should`: una parte dei guadagni
attribuiti ai sistemi multi-agente è soltanto calcolo in più. Alcuni
protocolli, regolati con cura, superano questo termine di paragone, e per
questo il confronto va rifatto sul proprio compito.

L'ultima chiede di tenere il ruolo solo se una misura lo conferma. La
prova è semplice: si toglie il ruolo, si ripete la misura, e se il risultato
non cambia il ruolo si elimina. Le misure sono quelle già viste per gli agenti,
e vanno lette tutte insieme, mai una sola: quante volte il compito riesce,
quanto è pulito il percorso che il sistema ha seguito per arrivarci, quanto
costa e quanto fa aspettare. Leggerle insieme impedisce di scambiare per un
progresso un'architettura che alza il successo di due punti e il costo di dieci
volte.

Alla base di tutte e quattro le clausole c'è la lezione di Brooks, mezzo secolo
dopo: il coordinamento è una voce di costo, e con una trascrizione condivisa
cresce più in fretta (con il quadrato dei turni) del beneficio che dovrebbe
giustificarlo. Il beneficio, a sua volta, ha il tetto della legge di Amdahl. [Un
sistema multi-agente ben progettato usa il minimo numero di agenti che risolve
il problema]{.pt-matita}, ciascuno con una finestra pulita e un compito che il
solista non riusciva a portare a termine.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Con una trascrizione condivisa (la chat di gruppo in cui, prima di
  scrivere, si rilegge tutto dall'inizio), ogni volta che gli interventi
  raddoppiano i messaggi da leggere si quadruplicano, perché ogni messaggio
  nuovo dovrà essere riletto da tutti quelli che parleranno dopo. Nel conto
  completo, che comprende anche le istruzioni di partenza, la crescita è un po’
  più lenta, ma resta molto rapida: quattro agenti che parlano otto volte
  ciascuno leggono 328.000 token, contro i 34.000 di un solista, cioè quasi
  dieci volte tanto, non quattro.
- La parte di lavoro che non si può dividere mette un tetto alla velocità: è
  la legge di Amdahl. Se su dieci ore di lavoro per un rapporto tre servono a
  decidere la scaletta e a rileggere alla fine, nessun numero di collaboratori
  chiude quel rapporto in meno di tre ore, e non si va più di tre volte e un
  terzo più veloci. Anche il guadagno che resta si riduce in fretta: passando
  da quattro persone a otto si risparmia meno di un'ora su dieci. E il tetto
  non si raggiunge nemmeno, perché ogni collaboratore in più fa perdere tempo
  anche agli altri: tenendone conto, le otto persone guadagnano pochi minuti
  rispetto alle quattro, e oltre la sesta persona assumere allunga il lavoro
  invece di accorciarlo.
- Gli errori si moltiplicano, non si compensano: è il telefono senza fili. Se
  ogni partecipante riferisce bene novantacinque volte su cento, dopo dieci
  passaggi la frase è intatta sei volte su dieci, e dopo venti poco più di tre.
  Basta però un controllo esterno a ogni passaggio (il cancello di verifica),
  che intercetti otto errori su dieci e faccia rifare il passaggio, perché i
  venti passaggi tornino a riuscire otto volte su dieci: è la verifica esterna
  a spezzare la catena.
- La squadra conviene in pochi casi, e i calcoli ne sanno valutare tre: quando
  il compito si divide in parti che non hanno bisogno di parlarsi mentre
  lavorano; quando serve un giudizio indipendente da chi ha prodotto il lavoro
  (il valore sta nel non aver già deciso, non nella potenza aggiunta); quando
  due lavori si disturbano a vicenda e conviene dare a ciascuno la sua
  scrivania, cioè un contesto pulito. In quest'ultimo caso, poi, il costo
  smette di esplodere: nessuno legge le carte degli altri, e quattro agenti
  costano quattro volte un solista invece di dieci. C'è poi un quarto caso, che
  i calcoli non misurano: separare i permessi, perché chi scrive il codice non
  sia chi lo esegue.
- I fallimenti reali {cite}`cemri2025why` si raggruppano in tre famiglie:
  specifiche e progetto (un vincolo del compito o del ruolo non rispettato, un
  passo rifatto inutilmente: è la famiglia più numerosa); disallineamento fra
  agenti (ognuno ha un'idea diversa di ciò che sta succedendo, sotto una
  conversazione perfettamente fluente: qui formati e protocolli aiutano, ma non
  bastano); verifica e terminazione (si approva senza poter controllare, oppure
  ci si ferma troppo presto).
- La regola prudente: il problema va documentato, non intuito; il confronto si
  fa contro un singolo agente ben progettato e a parità di token spesi; il
  ruolo si tiene solo se, togliendolo, il risultato peggiora.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Con una trascrizione condivisa il costo cresce con il quadrato dei turni,
  $\sum_{t=1}^{T}(c_0 + t\bar{m}) = O(\bar{m}T^2)$, e poiché $T = NR$ è
  quadratico anche nel numero di agenti. Quattro agenti per otto iterazioni
  leggono $328.000$ token contro i $34.000$ di un solista: quasi dieci volte
  tanto, non quattro.
- La legge di Amdahl pone un tetto all'accelerazione: con una frazione seriale
  $s$ l'accelerazione vale al più $1/(s + (1-s)/N)$, che tende a $1/s$ per
  $N \to \infty$. Con $s = 0{,}3$ nessun numero di agenti supera $3{,}3\times$,
  e con una penale di coordinamento la curva torna a scendere dopo
  $N^{*}=\sqrt{(1-s)/\kappa}$.
- Gli errori si compongono: una catena di $n$ passi indipendenti, ciascuno
  corretto con probabilità $p$, è corretta con probabilità $p^n$. Con
  $p = 0{,}95$ dieci passi danno $0{,}60$ e venti $0{,}36$. Un cancello di
  verifica che intercetta l’$80\%$ degli errori, con il passo intercettato
  rifatto con successo, porta $p' = p + (1-p)\,r\,q$ a $0{,}99$ e i venti
  passi a $0{,}82$ (a $0{,}59$ se il rifacimento riesce con $q = 0{,}6$): è il
  cancello a spezzare la catena moltiplicativa.
- La squadra conviene in pochi casi, e tre si sanno valutare: il compito si
  decompone in parti quasi indipendenti (e se la dimensione del problema cresce
  con $N$ vale la legge di Gustafson, non quella di Amdahl); serve un giudizio
  indipendente (il valore sta nella decorrelazione dei contesti, che non tocca
  gli errori dovuti ai pesi); i contesti sono in conflitto e conviene
  separarli, e allora il sistema multi-agente è un modo di gestire il contesto
  (costo $O(NR^2)$ invece di $O(N^2R^2)$: la topologia determina l'esponente).
  Un quarto caso, la separazione dei permessi, riguarda la sicurezza e non
  compare nei calcoli.
- Su 1.642 trascrizioni di sette framework i fallimenti reali
  {cite}`cemri2025why` si raggruppano in tre famiglie: progetto del sistema
  (vincoli di compito e di ruolo disattesi, passi ripetuti, condizioni di
  arresto non riconosciute: 44,2%); disallineamento fra agenti (stati del mondo
  divergenti sotto una conversazione fluente: 32,3%, e qui protocolli e formati
  non bastano); verifica e terminazione (si approva senza poter provare, o ci si
  ferma troppo presto: 23,5%).
- La regola prudente: problema documentato; confronto contro un singolo agente
  ben progettato e a parità di budget di token (in queste condizioni il
  dibattito non batte in modo affidabile la self-consistency
  {cite}`smit2024should`); ruolo mantenuto solo se l'ablazione ne conferma
  l'utilità.
```

`````

Le forme che può prendere la comunicazione fra gli agenti sono poche e
ricorrenti, e la {doc}`sezione su chi parla con chi <topologie>` le mette a
confronto.
