---
titolo_ricerca: "Espressioni regolari e distanza di edit"
descrizione: "Gli strumenti classici per il testo: espressioni regolari,
  normalizzazione, distanza di edit e l'idea del canale rumoroso dei correttori
  ortografici."
---
# La cassetta degli attrezzi: espressioni regolari, normalizzazione e distanza di edit

Nell’{doc}`Introduzione </Introduzione/overview>` abbiamo incontrato ELIZA, il
programma con cui Joseph Weizenbaum dimostrò (suo malgrado) quanto sia facile
attribuire un'intelligenza a una macchina {cite}`weizenbaum1966eliza`. ELIZA
era fatta soltanto di regole scritte a mano da Weizenbaum e di un meccanismo di
ricerca di schemi nel testo, il **pattern matching**. Se l'utente scriveva «mi
sento triste», il programma riconosceva lo schema «mi sento X» e ricomponeva i
pezzi della frase nella domanda «Da quanto tempo ti senti X?», senza capire
nulla di ciò che leggeva.

Prima delle reti neurali, l'NLP era fatto in larga parte di schemi, regole e
conteggi. Questi strumenti si usano ancora ovunque: nel modulo di iscrizione
che segnala se l'indirizzo email non è valido, in `grep` e negli altri comandi
con cui da mezzo secolo i programmatori cercano testo dentro i file. Servono
soprattutto nella pulizia dei dati che precede qualunque modello, ad esempio
per togliere le righe doppie, per uniformare le date scritte in quattro modi
diversi o per accorgersi che «Milano» e «MILANO» sono la stessa città. Chi
lavora nel settore sa quanto tempo richieda questa pulizia, che nei progetti
reali è spesso la fase più lunga. Per questo, prima di insegnare a una rete
neurale a leggere, conviene imparare a usare questi strumenti.

```{figure} ../figures/nlp-classico-era-llm.svg
:name: fig-nlp-classico-vs-llm
:alt: "Due catene di lavoro sovrapposte, per lo stesso risultato. In alto la strada classica, in quattro stadi: si raccolgono i dati, li si etichetta a mano, si addestra un modello, lo si valuta; il cartellino dice «settimane». In basso la strada a prompt, in tre stadi: si scrive l'istruzione con qualche esempio, risponde un modello generalista che nessuno ha addestrato per quel compito, si controlla l'uscita; il cartellino dice «ore». Sotto, tre righe mettono a confronto i costi delle due strade."
:width: 100%

Due strade per lo stesso risultato, e due costi diversi. In alto quella
classica: dati raccolti, etichettati a mano, un modello addestrato apposta e
messo alla prova. In basso quella di oggi: si scrive l'istruzione in italiano,
e risponde un modello che per quel compito non è stato addestrato. La prima dà
un risultato solo dopo settimane, ma poi ogni testo costa pochissimo; la
seconda è pronta in poche ore e, quando il modello è un servizio, si paga a ogni
chiamata.
```

Il testo che si invia al modello della seconda strada si chiama **prompt**, la
parola con cui oggi si indica qualunque richiesta fatta a un modello. L'uso si
paga «a ogni chiamata» perché, nel caso più comune, il modello è un servizio:
funziona sui server di un fornitore, che si fa pagare in proporzione al testo
che il modello riceve e a quello che produce. Un modello a pesi aperti, cioè
scaricabile, si può eseguire su una macchina propria, e in quel caso il costo è
quello dell'hardware e dell'elettricità.

{numref}`fig-nlp-classico-vs-llm` mette a confronto le due strade per tempi e
costi, i criteri con cui sceglie chi deve consegnare un lavoro. Per non
abbandonare l'approccio classico c'è però anche una ragione di altro genere,
che riguarda gli strumenti stessi: si spiegano in una riga, si ispezionano un
passaggio alla volta e si correggono a mano. Un modello ti dice
se un indirizzo email è valido, e ha ragione *quasi sempre*; un'espressione
regolare combacia o non combacia con l'indirizzo, e se sbaglia puoi aprirla e
vedere in quale punto. Quando serve sapere *perché* è uscita una certa
risposta, o serve una garanzia invece di un «molto probabilmente», anche i
sistemi moderni si affidano ancora a questi strumenti.

## Le espressioni regolari: descrivere uno schema, non una parola

Il primo strumento risponde a una domanda concreta: come si cerca in un testo
qualcosa che non è una parola precisa, ma una *forma*? Può servire, ad esempio,
trovare tutte le date, tutti i CAP o tutti gli importi in euro. La risposta
sono le **espressioni regolari** (*regular expressions*, o *regex*), che
descrivono una forma con una riga di simboli.

Le espressioni regolari nascono negli anni Cinquanta, con uno scopo diverso
dalla ricerca nei testi. Il logico Stephen Kleene studiava i modelli matematici
del neurone proposti nel 1943 da Warren McCulloch e Walter Pitts, da cui parte
il {doc}`capitolo sulle reti neurali </RetiNeurali/overview>`. Per descrivere
quali sequenze di segnali potesse distinguere una rete di questi neuroni,
Kleene introdusse questa notazione {cite}`kleene1956representation`. Le
espressioni regolari e le reti neurali, gli strumenti «vecchi» e quelli «nuovi»
dell'NLP, hanno dunque la stessa origine.

Ken Thompson, uno dei padri del sistema operativo Unix, le portò dentro i
programmi alla fine degli anni Sessanta {cite}`thompson1968regular`. Le inserì
in due editor di testo, QED e poi `ed`, e da `ed` deriva `grep`, il comando con
cui i programmatori cercano ancora oggi una forma dentro i file. Il nome è la
sigla di un comando di `ed`, `g/re/p`, che cerca in tutto il testo (`g`)
l'espressione regolare (`re`) e stampa (`p`) le righe che la contengono.

`````{tab} Elementare

In una caccia al tesoro un indizio può dire «trova cinque cifre di fila» invece
di «trova 95125». Allo stesso modo, un'espressione regolare è la *descrizione
di uno schema* e non di una parola esatta. Lo schema «cinque cifre di fila»
trova tutti i CAP d'Italia; «una o due cifre, una barra, una o due cifre, una
barra, quattro cifre» trova tutte le date scritte come 3/7/2026; «la radice
*gatt-* seguita da una vocale» trova in una volta sola *gatto*, *gatta*,
*gatti* e *gatte*.

Un'espressione regolare somiglia alla funzione Trova del tuo editor di testi,
ma è molto più potente: invece di confrontare il testo lettera per lettera, lo
confronta *tipo* di lettera per tipo di lettera (qui ci vuole una cifra, qui
una lettera qualsiasi, qui uno spazio). Quando un sito ti segnala subito che il
numero di telefono che hai digitato non è valido, di solito un'espressione
regolare ha confrontato ciò che hai scritto con lo schema atteso, e ha trovato
che non combacia.

Questa potenza ha però un limite preciso, che non è frutto di una svista:
[un'espressione regolare non sa contare oltre un numero fissato in
anticipo]{.pt-matita}. Mentre scorre il testo da sinistra a destra, a ogni
carattere ricorda soltanto in quale punto dello schema si trova, e non quante
volte ci è già passata. Per questo non si può scrivere un'espressione regolare
che verifichi «ogni parentesi aperta ne ha una chiusa» quando le parentesi si
possono annidare senza limiti: dovrebbe tenere il conto di quante parentesi ha
aperto, e non ha un posto in cui annotarlo. Lo stesso vale per le frasi dentro
le frasi, che sono parentesi fatte di parole: in «il topo che il gatto che il
cane insegue rincorre scappa» ogni soggetto aspetta il proprio verbo, e
l'ultimo arrivato, il cane, è il primo a trovarlo, come l'ultima parentesi
aperta è la prima a chiudersi. Per analizzarle serviranno gli strumenti della
{doc}`sezione su sintassi e
parsing </NaturalLanguageProcessing/struttura-frase>`.

Bisogna poi distinguere lo schema dal programma che lo esegue. `grep` legge il
testo una volta sola, dall'inizio alla fine, ricordando soltanto il punto dello
schema in cui si trova, e il tempo che impiega cresce in proporzione alla
lunghezza del testo. Altri programmi, fra cui il modulo di Python che si userà
fra poco, lavorano invece per tentativi: provano una strada e, se non porta da
nessuna parte, tornano al bivio e ne provano un'altra. Lavorano così perché
offrono qualcosa in più, che con una sola lettura del testo non si può
ottenere: per esempio la possibilità di chiedere che un pezzo di testo si
ripeta identico più avanti (la stessa parola due volte, come in «ciao ciao»).
Quasi sempre, comunque, anche questi programmi terminano in un istante.

Su certi schemi, però, non è così: prendi quello formato da «uno o più gruppi,
ciascuno di una o più *a*, e poi la fine della riga», e applicalo alla riga
*aaa!*. Il programma prova a dividere le tre *a* in gruppi in tutti i modi
possibili: *aaa*; *aa* e *a*; *a* e *aa*; *a*, *a* e *a*. I modi sono quattro e
nessuno funziona, perché dopo le *a* c'è il punto esclamativo e non la fine
della riga; ma per saperlo il programma deve provarli tutti. Con quattro *a* i
modi sono otto, con cinque sono sedici: ogni *a* in più raddoppia il numero dei
modi, e con trenta *a* sono più di cinquecento milioni. Così, su una riga che
si scrive in due secondi, il programma si blocca. Chi usa un'espressione
regolare in un modulo aperto al pubblico deve saperlo, perché chiunque può
scrivere nel modulo una riga di questo tipo. Il rimedio è vietare al programma
di tornare sui suoi passi in quel punto dello schema, oppure scegliere un
programma che legge il testo una volta sola, come `grep`.

`````

`````{tab} Superiore

Un'espressione regolare è una stringa che definisce un insieme di stringhe (un
*linguaggio*). I costrutti essenziali sono pochi:

| Costrutto | Significato | Esempio | Trova |
|---|---|---|---|
| `[oaie]` | una tra le lettere elencate | `gatt[oaie]` | *gatto*, *gatta*, … |
| `\d`, `\w`, `\s` | cifra, carattere di parola, spazio | `\d\d` | *42* |
| `*`, `+`, `?` | zero o più, una o più, opzionale | `carr?o` | *caro*, *carro* |
| `{n}`, `{n,m}` | esattamente $n$, da $n$ a $m$ ripetizioni | `\d{5}` | *95125* |
| `^`, `$`, `\b` | inizio riga, fine riga, confine di parola | `^Il` | *Il* a inizio riga |
| `(...)` | gruppo da catturare | `(\d+)/(\d+)` | giorno e mese, separati |
| `\|` | alternanza (oppure) | `gatto\|micio` | *gatto* o *micio* |

In senso formale, un'espressione regolare si costruisce a partire dai simboli
dell'alfabeto con tre sole operazioni: l'unione ($r \mid s$), la concatenazione
($rs$) e la stella di Kleene ($r^*$, zero o più ripetizioni). Le classi, i
quantificatori e le ripetizioni contate della tabella sono abbreviazioni di
queste operazioni. Il teorema di Kleene {cite}`kleene1956representation`
afferma che i linguaggi descritti in questo modo coincidono con quelli
riconosciuti da un **automa a stati finiti**. La costruzione di Thompson
{cite}`thompson1968regular` traduce un'espressione di lunghezza $m$ in un
automa non deterministico con $O(m)$ stati, che si simula su un testo di
lunghezza $n$ in tempo $O(nm)$. Rendendo l'automa deterministico il tempo sul
testo scende a $O(n)$, ma il numero di stati può crescere, nel caso peggiore,
in modo esponenziale con $m$.

L'equivalenza con gli automi a stati finiti comporta un limite espressivo
preciso: un automa di questo tipo non sa *contare*. Lo dimostra il lemma di
pompaggio: in un linguaggio regolare esiste una lunghezza $p$ oltre la quale
ogni stringa contiene, fra i suoi primi $p$ simboli, una sottostringa non vuota
che si può ripetere quante volte si vuole senza uscire dal linguaggio. Il
linguaggio $\{a^k b^k : k \ge 1\}$, la forma più semplice di parentesi
bilanciate, non soddisfa questa proprietà: in $a^p b^p$ la sottostringa
ripetibile sarebbe composta di sole $a$, e ripeterla altererebbe l'uguaglianza
fra il numero di $a$ e quello di $b$. [Nessuna espressione regolare può quindi
verificare strutture annidate a profondità arbitraria]{.pt-matita}, come le
parentesi bilanciate o le subordinate incassate l'una nel mezzo dell'altra. Per
la sintassi delle lingue naturali servono strumenti più potenti, oppure modelli
che la apprendono dai dati.

La garanzia di un tempo lineare nella lunghezza del testo viene dall'automa,
non dal teorema, e riguarda i motori che costruiscono l'automa, come `grep` o
RE2. Il modulo `re` di Python non lo costruisce: procede per *backtracking*,
provando una strada e tornando indietro quando fallisce, e per questo la
garanzia decade anche su schemi formalmente regolari. Lo schema `^(a+)+$`
descrive un insieme molto semplice, quello delle stringhe di sole `a`, e `grep`
lo tratta in un istante. Il modulo `re`, applicato a un input ostile, impiega
invece un tempo che raddoppia a ogni carattere in più, perché prova una per una
le $2^{n-1}$ scomposizioni di $n$ lettere in gruppi. Inoltre i costrutti
aggiuntivi del modulo (le *backreference*, che impongono a una sottostringa già
catturata di ripetersi identica) descrivono linguaggi non regolari, ed escono
quindi dalla portata del teorema. Da Python 3.11 il modulo dispone dei
quantificatori possessivi (`a++`) e dei gruppi atomici (`(?>...)`), che
impediscono al motore di tornare indietro dentro quella parte dello schema: con
`(a++)+` al posto di `(a+)+`, la ricerca sullo stesso input ostile termina
subito. L'alternativa è un motore a tempo lineare come RE2, che per garantire
questo tempo rinuncia alle backreference.

`````

In Python le espressioni regolari si trovano nel modulo `re`, che si importa
all'inizio del programma. Per leggere le espressioni che useremo bastano sei
costrutti: `\d` (una cifra qualsiasi), `{5}` e `{1,2}` (rispettivamente cinque
ripetizioni dell'elemento precedente, oppure una o due), `[oaie]` (una lettera
fra quelle elencate), `\b` (il confine di una parola, che impedisce di trovare
un frammento dentro una parola più lunga) e le parentesi tonde (un gruppo, cioè
una parte da estrarre a sé). Così `\b\d{5}\b` riconosce cinque cifre isolate,
cioè un CAP. La `r` davanti alle virgolette, come in `r"\d{5}"`, dice a Python
di prendere le barre rovesciate alla lettera, invece di interpretarle.

Proviamo queste espressioni sulla frase del gatto nero, arricchita di qualche
dettaglio da estrarre:

```python
import re

testo = ("Il gatto nero salta sul muro di via dei Tigli 42. La gatta lo "
         "guarda dal balcone: CAP 95125, visita dal veterinario il "
         "3/7/2026 alle 18:30.")

# tutte le forme di "gatto": la radice gatt- più una vocale finale
re.findall(r"\bgatt[oaie]\b", testo)
# ['gatto', 'gatta']

# il CAP: esattamente cinque cifre isolate
re.findall(r"\b\d{5}\b", testo)
# ['95125']

# una data giorno/mese/anno
re.findall(r"\b\d{1,2}/\d{1,2}/\d{4}\b", testo)
# ['3/7/2026']

# gruppi: catturare giorno, mese e anno separatamente
m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", testo)
m.group(1), m.group(2), m.group(3)
# ('3', '7', '2026')
```

Le espressioni regolari, però, non *capiscono* niente: trovano forme e non
significati, come ELIZA, che riconosceva «mi sento X» senza avere idea di che
cosa fosse un sentimento. Bastano per estrarre un CAP, ma non per decidere se
una recensione è entusiasta o sarcastica: per compiti come il secondo servono i
modelli statistici.

## Normalizzare il testo: decidere cosa è «la stessa parola»

Il secondo strumento è meno appariscente ma altrettanto indispensabile, e parte
da un fatto: per un computer un testo è una sequenza di numeri. Lo standard
Unicode assegna a ogni carattere dei sistemi di scrittura del mondo un numero,
il suo **punto di codice** (*code point*), e quando il computer confronta due
parole confronta in realtà due sequenze di punti di codice.

Ne segue che per una macchina `Muro`, `muro` e `MURO` sono tre parole diverse,
perché la `M` maiuscola e la `m` minuscola hanno punti di codice diversi. C'è
poi un caso peggiore, in cui il confronto della macchina è corretto e il
risultato è comunque assurdo: la parola `perché` si può scrivere in due modi
che sullo schermo sono identici. Il primo usa una `é` sola, che corrisponde a
un solo punto di codice; il secondo usa una `e` seguita da un
*accento combinante*, cioè un segno separato che si sovrappone alla lettera, e
in questo caso i punti di codice sono due. Le due scritture hanno lo stesso
aspetto sulla pagina e un contenuto diverso in memoria, e così la parola
risulta diversa da sé stessa.

Prima di contare le parole di un testo, come si farà nella {doc}`sezione sulla
rappresentazione del testo </NaturalLanguageProcessing/rappresentare-testo>`,
bisogna dunque decidere quali varianti contare *insieme*. Questa scelta si
chiama **normalizzazione**.

`````{tab} Elementare

I fusilli integrali e i fusilli normali sono «pasta» o due cose diverse?
Dipende da che cosa vuoi cucinare, e finché non lo hai deciso non puoi nemmeno
contare i barattoli della dispensa. Con le parole la scelta è la stessa:
bisogna decidere quali varianti vanno nello stesso barattolo.

Portare tutto in minuscolo mette insieme *Muro* a inizio frase e *muro* in
mezzo alla frase. Si uniforma poi il modo in cui le lettere sono conservate in
memoria. Le due scritture di *perché*, quella con la *é* intera e quella con
l'accento appoggiato sopra la *e*, sono come due confezioni identiche sullo
scaffale con due codici a barre diversi: senza questo passaggio la cassa le
registrerebbe come due prodotti distinti. Si tolgono anche la punteggiatura e
le **stopword**, le parole-colla come *il*, *di*, *che*, *e*, che compaiono
dappertutto e proprio per questo non dicono nulla sull'argomento del testo.
Resta il passaggio più delicato: raggruppare le forme della stessa parola.
*Andavamo*, *andiamo* e *andrò* sono tutte forme del verbo *andare*.

Per quest'ultimo compito ci sono due strumenti. Lo **stemming** procede come un
paio di forbici: taglia la coda delle parole in modo puramente meccanico,
secondo regole fisse. È rapidissimo, e su *gatto*, *gatta* e *gatti* dà il
risultato giusto, perché da tutte e tre le parole resta *gatt*. Sui verbi
irregolari, invece, fallisce proprio dove sarebbe servito. Le forbici più usate
per l'italiano riducono *andavamo* ad *andavam*, *andiamo* ad *andiam* e
*andare* ad *andar*, mentre in *andrò* non trovano nemmeno una coda da
tagliare. Ne escono quattro etichette diverse e quattro barattoli, e il verbo
che si voleva raccogliere resta sparpagliato come prima.

La **lemmatizzazione** si basa sul vocabolario: risale alla forma base della
parola, il lemma, e da *andavamo* ricava davvero *andare*. Il vocabolario da
solo però non basta, come sa chiunque ne abbia aperto uno. *Porta* può essere
quella di casa oppure una voce del verbo *portare*, come in «porta la spesa», e
per decidere quale delle due sia bisogna leggere le parole intorno. La
lemmatizzazione è dunque più precisa dello stemming, ma è più lenta e molto più
faticosa da costruire.

Raggruppare ha comunque un inconveniente, che in dispensa si vede meglio che
sulla pagina. Chi cerca «pasta» adesso trova ogni cosa, ed era lo scopo; chi
cercava i fusilli integrali, però, non li distingue più dagli altri. Con le
parole succede lo stesso: si trova di più, ma si distingue di meno. In
italiano, dove un verbo ha decine di forme, questo compromesso di solito
conviene, ma va verificato sui testi su cui si lavora.

`````

`````{tab} Superiore

Normalizzare significa definire una funzione che associa a ogni variante
superficiale un rappresentante canonico. Le operazioni che la compongono sono
la minuscolizzazione (*case folding*), la normalizzazione Unicode (le forme
NFC/NFKC unificano caratteri composti e precomposti, come la *é* codificata con
uno o due punti di codice), la rimozione di punteggiatura e stopword e la
riduzione morfologica.

Per quest'ultima operazione, lo **stemming** applica regole di troncamento dei
suffissi. Il capostipite è l'algoritmo di Porter per l'inglese
{cite}`porter1980algorithm`, esteso ad altre lingue, italiano compreso, con
Snowball, il linguaggio in cui Porter ha poi scritto gli stemmer delle varie
lingue {cite}`porter2001snowball`. Si tratta di una funzione puramente
ortografica, priva di dizionario. Lo stemmer Snowball italiano riconduce
correttamente *gatto*, *gatta* e *gatti* a *gatt*, ma spezza il paradigma di
*andare* in tre temi diversi: *andavamo* → *andavam*, *andiamo* → *andiam*,
*andare* → *andar*. La **lemmatizzazione** richiede invece un'analisi
morfologica con dizionario e contesto (per disambiguare, ad esempio, *porta*
sostantivo da *porta* voce del verbo *portare*) e restituisce il lemma:
*andavamo* → *andare*.

Nei sistemi basati sul conteggio la riduzione morfologica aumenta la *recall*,
perché una query e un documento si incontrano anche se le loro parole sono
flesse in modo diverso. D'altra parte riduce un po’ la *precision*: forme
distinte finiscono nello stesso rappresentante. Per una lingua flessiva come
l'italiano il compromesso è di solito favorevole nei sistemi di ricerca, ma
quanto lo sia dipende dalla collezione e dal compito, e va misurato.

`````

In Python bastano poche righe per una catena di normalizzazione essenziale. Il
programma definisce una funzione che compie tre operazioni, una dopo l'altra.
La sua prima riga uniforma le codifiche e risolve il caso del `perché` scritto
in due modi: `NFKC` è il nome della regola che ricompone lettera e accento in
un carattere unico, e che riporta anche un esponente come `²` a un `2` normale.
Poi la funzione porta tutto in minuscolo, e infine elimina la punteggiatura e
le stopword. Nella terza riga, `[^\w\s]` si legge «tutto ciò che *non* è né
una lettera o cifra (`\w`) né uno spazio (`\s`)»: il `^` dentro le parentesi
quadre rovescia l'elenco, e quindi quella parte dello schema riconosce la
punteggiatura, apostrofo compreso. Per questo fra le stopword ci sono anche le
forme elise: «dell'isola» diventa «dell isola», e senza `dell` nell'elenco quel
frammento resterebbe fra le parole contate.

```python
import re
import unicodedata

STOPWORD = {"il", "lo", "la", "i", "gli", "le", "un", "una", "di", "a",
            "da", "in", "su", "sul", "per", "con", "e", "che", "è",
            "l", "dell", "all", "nell", "sull", "d"}     # e le forme elise

def normalizza(testo):
    testo = unicodedata.normalize("NFKC", testo)  # codifiche Unicode uniformi
    testo = testo.casefold()                      # tutto minuscolo (ß → ss)
    testo = re.sub(r"[^\w\s]", " ", testo)        # via la punteggiatura
    return [p for p in testo.split() if p not in STOPWORD]

print(normalizza("Il gatto NERO salta sul muro!"))
print(normalizza("L'uomo dell'isola è andato a casa dell'amico"))
```

```text
['gatto', 'nero', 'salta', 'muro']
['uomo', 'isola', 'andato', 'casa', 'amico']
```

La normalizzazione serve quando si rappresenta il testo *contando le parole*,
come nella {doc}`rappresentazione del
testo </NaturalLanguageProcessing/rappresentare-testo>` e nei motori di ricerca
classici: in questi casi normalizzare bene fa la differenza fra trovare un
documento e non trovarlo.

Le reti neurali moderne, invece, hanno progressivamente smesso di scartare
informazione, perché maiuscole, accenti e desinenze *contribuiscono al
significato*. Nella frase «Ho dato a Rosa una rosa» la parola con la maiuscola
è un nome proprio e quella con la minuscola un fiore: portate entrambe in
minuscolo diventano la stessa parola, e il senso si perde. Anziché eliminare
informazione, le reti suddividono il testo in un altro modo: lo conservano così
com'è e lo spezzano in unità più piccole della parola. Una parola lunga e rara
come *straordinariamente* entra nel vocabolario divisa in parti, quelle che
ricorrono in molte altre parole. Come si scelgono queste parti, e come le
sceglie un tokenizzatore usato in pratica, si vede nella sezione {doc}`Come si
spezza il testo </NaturalLanguageProcessing/tokenizzatori>`. [La
normalizzazione aggressiva è dunque uno strumento da usare quando si conta, non
un obbligo universale]{.pt-matita}.

## La distanza di edit: quante mosse da una parola all'altra

Il terzo strumento nasce da un'esperienza quotidiana: digiti «gatot» e il
telefono capisce che intendevi «gatto». Come fa a sapere che «gatot» somiglia a
«gatto» più che a «divano»? Serve un modo per *misurare* la distanza fra due
parole. La misura standard porta il nome del matematico sovietico Vladimir
Levenshtein, che la introdusse nel 1965 {cite}`levenshtein1966binary`. Il suo
articolo, di poche pagine, non parlava affatto di parole, ma di codici binari
per correggere gli errori di trasmissione, e le sue «parole» erano sequenze di
0 e 1. Il nome **distanza di Levenshtein**, riferito alla versione per il
testo, si affermò solo in seguito.

`````{tab} Elementare

Sul tavolo cinque tessere formano la parola *carta*, e bisogna arrivare a
*casa*. Le azioni permesse sono tre: cambiare una tessera con un'altra (una
sostituzione), toglierne una (una cancellazione) o infilarne una nuova
(un'inserzione). Ogni azione vale una mossa e vince chi ne fa meno: il numero
di mosse della strada più corta è la **distanza di edit** (*edit distance*) fra
le due parole.

Da *casa* a *cosa* basta cambiare la prima *a* in *o*, e la distanza è 1. Da
*carta* a *casa* le mosse sono due: prima si toglie la *r* (*carta* → *cata*),
poi si cambia la *t* in *s* (*cata* → *casa*). Con una mossa sola non ci
arrivi, per quanto tu provi, perché le tessere sono in numero diverso: una va
tolta per forza, e dopo averla tolta il resto non combacia ancora.

Più la strada è corta, più le due parole si somigliano. *Gatot* dista 2 da
*gatto* e 5 da *divano*: si infilano una *d* e una *i* davanti (*digatot*), si
cambia la *g* in *v* (*divatot*) e la *t* in *n* (*divanot*), e infine si
toglie la *t* finale (*divano*). Per questo il correttore del telefono propone
*gatto*.

Quella da cinque mosse, però, è soltanto *una* strada, e niente garantisce
ancora che sia la più corta: è questa l'unica difficoltà del gioco. Su parole
di quattro lettere lo si vede a occhio, ma su parole lunghe le strade possibili
sono troppe. Serve allora un foglio a quadretti, con la parola *muro* scritta
lungo il bordo di sinistra e la parola *mare* lungo il bordo in alto. Ogni
casella riguarda soltanto l'inizio delle due parole, quello che si legge fino a
quella riga e fino a quella colonna, e indica quante mosse servono per passare
da un inizio all'altro:

|   | (niente) | m | a | r | e |
|---|---|---|---|---|---|
| (niente) | 0 | 1 | 2 | 3 | 4 |
| m | 1 | 0 | 1 | 2 | 3 |
| u | 2 | 1 | 1 | 2 | 3 |
| r | 3 | 2 | 2 | 1 | 2 |
| o | 4 | 3 | 3 | 2 | **2** |

La prima riga e la prima colonna si riempiono senza calcoli: per andare da
niente a *m*, *ma*, *mar*, *mare* si infilano 1, 2, 3, 4 tessere. Per ogni
altra casella si guardano le tre vicine, e ciascuna corrisponde a un'azione.
Dalla casella sopra si arriva togliendo l'ultima tessera della parola di
sinistra; da quella a sinistra, infilando l'ultima tessera della parola in
alto; da quella in diagonale, accoppiando le due ultime tessere. Si prende il
numero più piccolo fra le tre vicine e gli si aggiunge 1, con un'unica
eccezione: se l'ultima tessera di sinistra e l'ultima in alto portano la stessa
lettera, si ricopia il numero della diagonale senza aggiungere niente, perché
quelle due tessere combaciano già.

Riempiamo insieme la casella che sta sulla riga della *u* e sulla colonna della
*a*. Sopra c'è 1, a sinistra c'è 1 e in diagonale c'è 0. La *u* e la *a* sono
lettere diverse, quindi l'eccezione non vale: si prende il più piccolo, 0, e
aggiungendo 1 si ottiene 1, il numero che compare nella casella. Prova a
riempirne un'altra: il procedimento è sempre lo stesso.

In fondo a destra c'è la risposta, 2: da *muro* a *mare* si cambiano due
tessere, la *u* in *a* e la *o* in *e*. Ed è davvero il minimo, perché ogni
casella ha scelto, fra le tre azioni, quella che richiede meno mosse, e un
quarto modo di arrivare in una casella non esiste: nessuna scorciatoia può
sfuggire al conto. Su parole di poche lettere il foglio si riempie in un
attimo. Ha però una casella per ogni coppia di lettere, una della prima parola
e una della seconda, e per due testi di mille lettere le caselle sono un
milione: [quando i due testi sono molto diversi, nessuno conosce un modo di
saltarne la maggior parte]{.pt-matita}.

`````

`````{tab} Superiore

Date due stringhe $a = a_1 \cdots a_n$ e $b = b_1 \cdots b_m$, la distanza di
Levenshtein è il costo minimo per trasformare $a$ in $b$ con inserzioni,
cancellazioni e sostituzioni di costo unitario. Si calcola con la
programmazione dinamica: sia $D_{i,j}$ la distanza tra il prefisso
$a_1 \cdots a_i$ e il prefisso $b_1 \cdots b_j$. Allora

$$
D_{i,0} = i, \qquad D_{0,j} = j,
$$

$$
D_{i,j} = \min
\begin{cases}
D_{i-1,\,j} + 1 & \text{(cancellazione di } a_i\text{)}\\[2pt]
D_{i,\,j-1} + 1 & \text{(inserzione di } b_j\text{)}\\[2pt]
D_{i-1,\,j-1} + \mathbb{1}[a_i \neq b_j] & \text{(sostituzione, o lettere uguali)}
\end{cases}
$$

dove $\mathbb{1}[a_i \neq b_j]$ vale 1 se le lettere differiscono e 0 se
coincidono. I tre casi corrispondono a ciò che si può fare con le ultime
lettere dei due prefissi: si cancella quella del primo, si inserisce quella del
secondo, oppure le due lettere si mettono in corrispondenza. Ogni caso
riconduce a un sottoproblema più piccolo, già risolto. Compiliamo la tabella
per *muro* → *mare*: la riga e la colonna di $\varepsilon$, la stringa vuota,
sono i casi base, e ogni altra cella, procedendo riga per riga, applica la
ricorrenza:

|   | $\varepsilon$ | m | a | r | e |
|---|---|---|---|---|---|
| $\varepsilon$ | **0** | 1 | 2 | 3 | 4 |
| m | 1 | **0** | 1 | 2 | 3 |
| u | 2 | 1 | **1** | 2 | 3 |
| r | 3 | 2 | 2 | **1** | 2 |
| o | 4 | 3 | 3 | 2 | **2** |

L'angolo in basso a destra dà $D_{4,4} = 2$: bastano due sostituzioni (*u* →
*a*, *o* → *e*), e il percorso ottimo, evidenziato in grassetto, scende lungo
la diagonale e aumenta di 1 soltanto dove le lettere differiscono.

La tabella ha $(n+1)(m+1)$ celle e ogni cella richiede un confronto, per cui la
complessità in tempo è $O(nm)$. In memoria si può scendere a $O(\min(n,m))$
conservando soltanto due righe e orientando la tabella lungo la stringa più
corta. La formulazione tabellare è nota anche come algoritmo di Wagner–Fischer
{cite}`wagner1974string`.

Il nome di distanza è meritato, perché si tratta di una metrica: è nulla solo
fra stringhe uguali, è simmetrica e soddisfa la disuguaglianza triangolare. Con
costi di inserzione, cancellazione e sostituzione diversi da 1 diventa la
distanza pesata che serve al canale rumoroso. Conservando inoltre in ogni cella
la scelta che l'ha prodotta, si ricostruisce l'allineamento, cioè quali lettere
si corrispondono: è lo schema con cui Needleman e Wunsch
{cite}`needleman1970general` allineano le sequenze di proteine. La stessa
programmazione dinamica tornerà con l'algoritmo di Viterbi, nella {doc}`sezione
sul POS tagging </NaturalLanguageProcessing/etichettare-sequenze>`.

[Per questa distanza non si conosce, nel caso peggiore, un algoritmo
sostanzialmente più veloce della programmazione dinamica]{.pt-matita}: Backurs
e Indyk {cite}`backurs2015edit` dimostrano che un tempo $O(n^{2-\delta})$, per
un qualunque $\delta > 0$, smentirebbe la *Strong Exponential Time Hypothesis*,
una congettura su cui poggiano anche i limiti inferiori di diversi altri
problemi importanti.

Una quarta mossa, lo scambio di due lettere adiacenti, si deve a Fred Damerau,
il cui lavoro del 1964 precede di un anno l'articolo di Levenshtein. Con questa
mossa la distanza fra «gatot» e «gatto» scende da 2 a 1, coerentemente con
l'osservazione di Damerau secondo cui circa quattro refusi su cinque sono a una
sola mossa dalla parola giusta {cite}`damerau1964technique`.

`````

Il programma riempie la tabella come la si è riempita a mano, una riga alla
volta, e ne tiene in memoria soltanto la riga precedente, l'unica che serve per
calcolare la successiva:

```python
def levenshtein(a, b):
    prec = list(range(len(b) + 1))          # riga dei casi base D[0][j] = j
    for i, ca in enumerate(a, start=1):
        cur = [i]                           # caso base D[i][0] = i
        for j, cb in enumerate(b, start=1):
            costo = 0 if ca == cb else 1
            cur.append(min(prec[j] + 1,          # cancellazione
                           cur[j - 1] + 1,       # inserzione
                           prec[j - 1] + costo)) # sostituzione o lettera uguale
        prec = cur
    return prec[-1]

levenshtein("muro", "mare")   # 2
levenshtein("carta", "casa")  # 2
levenshtein("gatot", "gatto") # 2
```

## Dal refuso al correttore: l'idea del canale rumoroso

Con la distanza di edit il correttore ortografico sembra già pronto: basterebbe
suggerire la parola più vicina a quella digitata. Un esempio mostra però che
non funziona: se scrivi «cane» quando volevi «case», le due parole distano una
mossa sola. Ma a distanza uno da «cane» ci sono anche «pane», «rane», «cani»,
«can» e altre ancora. [Sono tutte ugualmente vicine, e la vicinanza non sa dire
quale volevi]{.pt-matita}: bisogna chiedersi anche *quanto è verosimile che tu
abbia sbagliato in quel modo*, e quanto è frequente quella parola.

Il quadro teorico giusto viene dalla teoria dell'informazione, la disciplina
fondata da Claude Shannon nel 1948 {cite}`shannon1948mathematical`. Shannon
studiava che cosa succede a un messaggio quando viaggia lungo un canale che può
alterarlo, come una linea telefonica disturbata, una radio o un disco
graffiato. Il correttore prende in prestito questa immagine: chi scrive aveva
in mente la parola giusta, poi quella parola è passata attraverso un **canale
rumoroso** (le dita, la tastiera, la fretta) che ogni tanto la storpia.
Correggere vuol dire risalire il canale e indovinare che cosa c'era al suo
ingresso.

La correzione si fa in due tempi. Nel primo si compila una lista corta di
candidati: le parole del vocabolario che stanno a distanza di edit 1 o 2 dalla
stringa digitata. Il limite di 2 è una scelta pratica, fondata su un dato: la
stragrande maggioranza dei refusi sta a una sola mossa dalla parola giusta, e
allargare la ricerca a 3 farebbe entrare migliaia di candidati per pochissimi
refusi in più.

Nel secondo tempo si confrontano i candidati: a ciascuno si assegnano due
probabilità, che poi si moltiplicano, come si fa per due eventi che devono
accadere insieme. La prima viene dal *modello di linguaggio* e dice quanto
quella parola è frequente; la seconda viene dal **modello del canale** e dice
quanto è facile che il rumore l'abbia trasformata in ciò che si legge. Nessuno
fissa a mano la seconda probabilità: la si ricava contando, su un archivio di
refusi, quante volte una certa svista è capitata davvero. Vince il candidato
con il prodotto più alto.

Mark Kernighan, Kenneth Church e William Gale misero in pratica questa idea già
nel 1990, con un correttore che non conteneva nemmeno una regola di grammatica,
ma soltanto conteggi[^kern].

[^kern]: Il nome di battesimo qui non è un vezzo. Mark D. Kernighan, degli AT&T
Bell Laboratories, non va confuso con Brian W. Kernighan, coautore del manuale
del linguaggio di programmazione C e uno degli artefici di quell'Unix da cui
vengono `ed` e `grep`: stesso cognome, stessi laboratori, argomenti
confinanti. L'articolo del 1990 è *A Spelling Correction Program Based on a
Noisy Channel Model*.

`````{tab} Elementare

Riprendiamo l'esempio di «gatot». Fra i candidati c'è *gatto*, che è una parola
frequente: diciamo che nei testi una parola su ventimila è *gatto*. Per
arrivare da *gatto* a *gatot* il dito ha scambiato due lettere vicine, la *t* e
la *o*. Nel gioco delle tessere questo scambio costava due mosse, perché lì si
potevano soltanto cambiare, togliere o infilare tessere; per chi scrive di
fretta, invece, è una svista sola, e i correttori la contano come una quarta
mossa, lo *scambio*. Resta da stabilire quanto sia probabile quella svista,
proprio su quelle due lettere di quella parola: poco, diciamo una volta su
cinquemila. La probabilità complessiva di *gatto* è allora un ventimillesimo
per un cinquemillesimo, cioè una su cento milioni.

Sembra pochissimo, ma quello che conta è il confronto con gli altri candidati.
Il candidato *gatot*, la parola lasciata così com'è, non sta nel vocabolario:
la sua prima probabilità è zero, e zero moltiplicato per qualunque numero fa
zero. Fra i due vince quindi *gatto*, la parola che il telefono suggerisce.

La seconda probabilità, però, da dove viene? Kernighan, Church e Gale non
avevano un archivio di refusi già corretti a mano, e lo hanno costruito da sé.
Hanno avviato il correttore con tutte le sviste ugualmente probabili, gli hanno
fatto correggere un anno intero di notizie d'agenzia e hanno contato quali
sviste avesse riparato il correttore stesso. Con quei conteggi lo hanno fatto
ripartire, e hanno ripetuto il procedimento più volte.

Il loro correttore, tuttavia, non legge la frase intorno alla parola. Guarda la
parola isolata, e quando il refuso è a sua volta una parola vera, come «cane»
al posto di «case», non ha niente che lo insospettisca. E anche quando
riconosce il refuso, a volte sceglie il candidato sbagliato: nel loro esempio
più noto il refuso *acress* diventa *acres*, «acri», mentre la frase parlava di
un'attrice, *actress*.

`````

`````{tab} Superiore

Per la stringa digitata $x$ e l'insieme $\mathcal{C}(x)$ dei candidati a
distanza di edit al più 2, il correttore sceglie

$$
\hat{w} = \arg\max_{w \in \mathcal{C}(x)} P(w \mid x)
= \arg\max_{w \in \mathcal{C}(x)} P(x \mid w)\,P(w),
$$

dove $P(w)$ è il modello di linguaggio e $P(x \mid w)$ il modello del canale.
Per la regola di Bayes, infatti, $P(w \mid x) = P(x \mid w)\,P(w)/P(x)$, e il
denominatore $P(x)$, uguale per tutti i candidati, non cambia l’$\arg\max$. La
probabilità $P(x \mid w)$ riguarda *quella* trasformazione, non un errore
qualunque, ed è quindi piccola: nella tabella di Kernighan, Church e Gale
{cite}`kernighan1990spelling` le probabilità di canale dei candidati sono
comprese fra $10^{-4}$ e $10^{-7}$ circa.

Il loro programma ammette soltanto i candidati a una mossa sola, con le quattro
mosse di Damerau (sostituzione, cancellazione, inserzione e scambio di due
lettere adiacenti), e stima il canale con quattro matrici di confusione fra
caratteri, una per mossa (`sub`, `del`, `add`, `rev`). Queste matrici non vanno
confuse con la matrice di confusione di un classificatore. La probabilità di
cancellare $y$ dopo $x$, per esempio, è $\mathrm{del}[x,y]$ diviso il numero di
volte in cui la coppia $xy$ compare nel corpus. Gli autori non dispongono di
refusi già corretti a mano, e stimano le matrici con una procedura di
*bootstrapping*: partono da confusioni tutte ugualmente probabili, correggono
con queste i refusi di un anno di notizie dell'Associated Press, aggiornano le
matrici con le correzioni scelte e ripetono, applicando ai conteggi lo
smoothing di Good e Turing.

Il modello di linguaggio è un unigramma, stimato come $P(w) =
(\mathrm{freq}(w) + 0{,}5)/N$ su $N = 44$ milioni di parole dello stesso
archivio. Si tratta di uno smoothing additivo con $k = 1/2$, al quale però
manca il termine $k|V|$ al denominatore dell'add-$k$ dei {doc}`modelli
n-gram </NaturalLanguageProcessing/modelli-ngram>`. Le $P(w)$ quindi non
sommano a uno, ma questo non influisce sulla scelta della correzione più
probabile.

Il limite sta nell'unigramma, che considera ogni parola senza le vicine.
Nell'esempio dell'articolo, *acress*, i candidati a una mossa sono sei parole
raggiunte con sette trasformazioni, e il programma assegna ad *acres* il 45%
(somma di due inserzioni diverse della *s*), ad *actress* il 37% e ad *across*
il 18%. Gli autori osservano che la scelta giusta è probabilmente la seconda,
perché la frase parlava di una «stellar and versatile acress», e che al
programma servirebbe «a much better prior model». I {doc}`modelli
n-gram </NaturalLanguageProcessing/modelli-ngram>` supereranno questo limite
con un modello di linguaggio che guarda anche le parole vicine.

`````

La tabella della distanza di edit, del resto, non serve soltanto a correggere i
refusi. Con qualche modifica, per esempio assegnando a certe mosse un costo
superiore a 1, la stessa tabella allinea due sequenze di DNA in biologia e
individua le persone registrate due volte in un archivio, come «Giovanni Rossi»
e «Givanni Rossi». Questa misura torna poi nei {doc}`modelli di riconoscimento
vocale </SpeechRecognition/modelli-asr>` come criterio per valutare i programmi
che trascrivono il parlato. Lì le mosse si contano sulle parole e non più sulle
lettere: quante parole il programma ha sbagliato, saltato o aggiunto rispetto a
ciò che era stato detto. Quel numero, diviso per le parole della trascrizione
corretta, è il **WER** (*word error rate*), il tasso di errore per parola, che
può superare 1 se il programma aggiunge molte parole. Chi volesse approfondire
l'insieme di questi strumenti trova la trattazione di riferimento in Jurafsky e
Martin {cite}`jurafsky2026speech`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un’espressione regolare descrive una *forma* («cinque cifre di fila») e non
  una parola precisa: è una funzione Trova molto più potente. È perfetta per
  estrarre dati e per controllare che siano scritti bene, ma non sa capire un
  significato. E per un limite preciso, non per una svista, non sa seguire le
  frasi dentro le frasi quando si annidano senza limiti: per farlo dovrebbe
  ricordare quante ne ha aperte, e non sa contare oltre un numero fissato. I
  programmi che la eseguono per tentativi, inoltre, su certi schemi ambigui si
  bloccano.
- ELIZA, `grep` e il modulo che ti avverte che l'email non è valida cercano
  tutti degli schemi: è l'NLP «a regole», ancora diffuso ovunque nella pulizia
  dei dati.
- Normalizzare vuol dire decidere che cosa contare come «la stessa parola»: si
  porta tutto in minuscolo, si uniformano le codifiche, si tolgono le stopword
  e si raggruppano le forme di uno stesso verbo. Lo stemming taglia la coda
  delle parole come un paio di forbici, e lascia sparpagliate le forme dei
  verbi irregolari; la lemmatizzazione si basa sul vocabolario
  (*andavamo* → *andare*).
- Si normalizza con decisione quando si *conta*, come fanno i motori di ricerca
  e il sacchetto di parole della {doc}`rappresentazione del
  testo </NaturalLanguageProcessing/rappresentare-testo>`. I modelli neurali di
  oggi preferiscono invece conservare il testo com'è e dividerlo in unità più
  piccole della parola: come si scelgono queste unità lo spiega la
  {doc}`sezione sui tokenizzatori </NaturalLanguageProcessing/tokenizzatori>`.
- La distanza di edit è il numero minimo di mosse (sostituzione, cancellazione,
  inserzione) per passare da una parola all'altra: *gatot* dista 2 da *gatto*
  (1, se lo scambio di due lettere vicine conta come una mossa sola) e 5 da
  *divano*. Si calcola riempiendo una tabella, senza che nessuna scorciatoia
  possa sfuggire al conto.
- Il correttore ortografico la usa seguendo l'idea del *canale rumoroso*:
  prima compila la lista corta delle parole vicine a quella digitata, poi
  assegna a ciascuna due probabilità e le moltiplica. La prima dice quanto
  quella parola è comune, la seconda quanto è facile che un dito distratto la
  trasformi in ciò che è arrivato, e vince il prodotto più alto. Il correttore
  di Kernighan, Church e Gale, però, non legge la frase intorno alla parola. La
  stessa distanza, contata sulle parole invece che sulle lettere, tornerà nel
  capitolo sul riconoscimento vocale per misurare gli errori di una
  trascrizione.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Le espressioni regolari descrivono *schemi* («cinque cifre di fila») e non
  parole esatte. Sono perfette per estrarre e validare, ma non possono trattare
  né i significati né, per un limite matematico preciso, le strutture annidate
  a profondità arbitraria. Il modulo `re` di Python procede per backtracking, e
  su schemi ambigui può impiegare un tempo esponenziale.
- ELIZA, `grep` e i validatori dei moduli web si basano sul pattern matching,
  l'NLP «a regole» ancora presente ovunque nella pulizia dei dati.
- La normalizzazione (minuscole, Unicode, stopword) stabilisce che cosa contare
  come «la stessa parola». Lo stemming tronca i suffissi con regole fisse; la
  lemmatizzazione risale alla forma di dizionario (*andavamo* → *andare*).
- Una normalizzazione aggressiva serve quando si *conta* (ricerca,
  *bag-of-words*); i modelli neurali moderni preferiscono conservare il testo e
  suddividerlo in unità più piccole della parola, scelte da un tokenizzatore.
- La distanza di Levenshtein {cite}`levenshtein1966binary` è il numero minimo
  di inserzioni, cancellazioni e sostituzioni necessarie per trasformare una
  stringa nell'altra; si calcola con la programmazione dinamica in tempo
  $O(nm)$.
- Il correttore ortografico la usa all'interno del modello del *canale
  rumoroso*, $\arg\max_w P(x \mid w)\,P(w)$: fra i candidati vicini vince la
  parola frequente che il rumore trasforma facilmente in ciò che è stato
  digitato. Con un modello di linguaggio a unigrammi, però, la scelta ignora il
  contesto. La stessa distanza, contata sulle parole, diventerà il WER del
  riconoscimento vocale.
```
`````

Regole e distanze trattano il testo come una stringa di caratteri, e nessuna
delle due sa che *gatto* e *felino* parlano della stessa cosa: per andare oltre
la superficie delle parole serve la {doc}`rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>`.
