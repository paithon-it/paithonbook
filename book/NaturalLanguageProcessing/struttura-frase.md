---
titolo_ricerca: "Sintassi e parsing: l'albero della frase"
descrizione: "Come si ricava la struttura di una frase: costituenti e
  dipendenze, l'esplosione degli alberi possibili, l'algoritmo CKY, i treebank e
  la sintassi oggi."
---
# La struttura nascosta della frase: sintassi e parsing

«Ho visto un uomo con il binocolo». Chi ha il binocolo? Se ce l'ho io, «con il
binocolo» si riferisce al verbo e dice *come* ho visto; se ce l'ha lui, si
riferisce al nome e dice *quale* uomo ho visto. Le etichette del {doc}`POS
tagging <etichettare-sequenze>`, da sole, non bastano a distinguere i due casi,
perché il POS tagging assegna a entrambe le letture la stessa identica
sequenza: ausiliare, verbo, articolo, nome, preposizione, articolo, nome.
Nell'esempio del POS tagging, «La vecchia porta la sbarra», l'ambiguità
riguardava le categorie grammaticali delle parole; nel binocolo riguarda un
livello superiore, cioè il modo in cui le parole si raggruppano. Le due
letture sono due strutture diverse costruite con le stesse parole, e non due
sfumature dello stesso significato.

La disciplina che studia queste strutture è la **sintassi**. Il procedimento
con cui un programma le ricava automaticamente si chiama **parsing**, o analisi
sintattica, e il programma che lo esegue si chiama *parser*. Se il POS tagging
corrisponde all'analisi grammaticale che si fa a scuola, il parsing corrisponde
all'analisi logica: stabilisce chi fa che cosa, a chi e con che cosa.

Per descrivere la struttura di una frase la linguistica usa due formalismi. La
struttura a *costituenti* raggruppa le parole in blocchi annidati l'uno dentro
l'altro; la struttura a *dipendenze* collega ogni parola alla parola da cui
dipende, con una freccia che porta il nome della relazione. I due formalismi
mettono quindi in luce aspetti diversi della frase, ma non sono indipendenti:
da un'analisi a costituenti si ricava un'analisi a dipendenze con regole che
indicano, in ogni blocco, la parola principale, mentre il passaggio inverso non
è univoco. Nella pratica l'NLP usa entrambi i formalismi.

## Scatole dentro scatole: i costituenti

Certe sequenze di parole si comportano come un blocco unico. Nella frase «Il
gatto nero salta sul muro» il gruppo «il gatto nero» si può spostare o
sostituire come un pezzo solo. Questi blocchi
si chiamano **sintagmi**, o costituenti, e si riconoscono con due prove: la
*sostituzione*, che rimpiazza il gruppo con una parola sola, e lo
*spostamento*, che lo porta tutto intero in un altro punto della frase. I tipi
più frequenti sono tre: il sintagma *nominale*, costruito attorno a un nome
(«il gatto nero»); il sintagma *verbale*, costruito attorno a un verbo («salta
sul muro»); il sintagma *preposizionale*, introdotto da una preposizione («sul
muro»).

`````{tab} Elementare

In un trasloco le forchette non si portano in strada una per una: si chiudono
in una scatola, e a viaggiare è la scatola. Nella frase succede la stessa cosa,
e per riconoscere quali parole viaggiano insieme ci sono due prove, che si
fanno a orecchio.

La prima è la prova di **sostituzione**: se un gruppo di parole si può
rimpiazzare con una parola sola, quel gruppo è una scatola. «Il gatto nero
salta sul muro» diventa «Lui salta sul muro», e la frase resta corretta.

La seconda è la prova di **spostamento**: una scatola si sposta tutta intera.
«Sul muro salta il gatto nero» è una frase italiana corretta, mentre «*Muro il
gatto nero salta sul*» non lo è: abbiamo strappato il cartone della scatola
«sul muro», e le forchette sono finite per terra.

Dentro la scatola «sul muro», poi, c'è una scatola più piccola, «il muro»: le
scatole stanno dentro altre scatole, fino alle singole parole. Nel verso
opposto, verso scatole sempre più grandi, non c'è invece un limite, perché una
scatola può stare dentro una scatola dello stesso tipo, e quella dentro
un'altra ancora: «il gatto del vicino del piano di
sopra» ne mette tre una dentro l'altra, e si potrebbe continuare a lungo. [I
modi di inscatolare sono pochi e sempre gli stessi, ma riusandoli si
costruiscono frasi lunghe quanto si vuole]{.pt-matita}, comprese quelle che
nessuno ha mai pronunciato.

Torniamo al binocolo. Se il binocolo è dell'uomo, c'è una scatola grande, «Ho
visto [un uomo con il binocolo]», e infatti puoi sostituirla tutta con «l'ho
visto», dove «lo» è l'uomo *col* binocolo. Se il binocolo è mio, le scatole
sono due, «Ho visto [un uomo] [con il binocolo]», e la seconda si può spostare
da sola: «Con il binocolo, ho visto un uomo» ha senso *solo* in questa
lettura. Le parole sono le stesse sette, ma le scatole si possono disegnare in
due modi, e l'ambiguità sta tutta in questa differenza.

`````

`````{tab} Superiore

Lo strumento formale è la **grammatica context-free** (CFG), che nasce in due
tempi. Nel 1956 Noam Chomsky {cite}`chomsky1956three` confronta tre modelli
matematici del linguaggio: i processi a stati finiti, strettamente legati agli
$n$-gram; le grammatiche a struttura sintagmatica; le grammatiche
trasformazionali. Ne ricava una tesi che avrà grande influenza: i modelli a
stati finiti non bastano, perché la sintassi annida dipendenze a distanza
arbitraria. Il nome *context-free* e la classificazione in quattro livelli oggi
nota come *gerarchia di Chomsky* arrivano tre anni dopo
{cite}`chomsky1959certain`. La stessa classe di grammatiche, ritrovata per
altra via con la BNF di ALGOL, descrive la sintassi dei linguaggi di
programmazione.

Formalmente, una CFG è una quadrupla $G = (\mathcal{N}, \Sigma, R, S)$, dove
$\mathcal{N}$ è l'insieme dei simboli **non terminali** (le categorie
sintattiche, che nelle regole si scrivono in tondo: N per il nome, V per il
verbo); $\Sigma$ è il vocabolario dei **terminali** (le parole); $R$ è un
insieme di **regole di riscrittura** della forma $A \to \alpha$, con $A \in
\mathcal{N}$ e $\alpha$ sequenza di simboli; $S$ è il simbolo iniziale. Per il
frammento d'italiano che stiamo esaminando basta una grammatica giocattolo:

$$
\begin{aligned}
F &\to \text{AUX} \ \text{SV}
  &\qquad \text{SN} &\to \text{DET} \ \text{N} \\
\text{SV} &\to \text{V} \ \text{SN}
  &\qquad \text{SN} &\to \text{SN} \ \text{SP} \\
\text{SV} &\to \text{SV} \ \text{SP}
  &\qquad \text{SP} &\to \text{P} \ \text{SN}
\end{aligned}
$$

dove $F$ è la frase e fa da simbolo iniziale $S$; SN, SV e SP sono i sintagmi
nominale, verbale e preposizionale; le categorie lessicali (DET, N, V, AUX, P)
si riscrivono nelle parole. Una **derivazione** parte da $F$ e riscrive un
simbolo alla volta, finché restano solo parole, e l’**albero di
derivazione** ne registra la storia. La regola $\text{SN} \to \text{SN}\
\text{SP}$ introduce la ricorsione, poiché il simbolo a sinistra ricompare a
destra: per questo [sei regole generano infinite frasi]{.pt-matita}. La stessa
regola, in concorrenza con $\text{SV} \to \text{SV}\ \text{SP}$, produce
l'ambiguità del binocolo: l’*attacco del sintagma preposizionale* può
andare al nome oppure al verbo.

`````

## Frecce tra le parole: le dipendenze

Il secondo modo di descrivere la struttura risale alla tradizione europea di
Lucien Tesnière, il cui *Éléments de syntaxe structurale* uscì postumo nel 1959
{cite}`tesniere1959elements`. Qui non ci sono scatole: ogni parola è collegata
da una freccia alla parola da cui *dipende*, e la freccia porta un'etichetta
che ne dichiara il ruolo.

`````{tab} Elementare

In un organigramma aziendale ogni impiegato ha un solo capo, tranne
l'amministratore delegato, che non ne ha nessuno. Disegnata con le frecce, una
frase ha la stessa forma: ogni parola dipende da un'altra parola, tranne il
verbo principale, che fa la parte dell'amministratore delegato. In «Il gatto
nero salta sul muro» comanda «salta». Per lui lavorano «gatto», con la
qualifica di *soggetto* (chi compie l'azione), e «muro», con la qualifica di
complemento del verbo (a scuola si direbbe complemento di luogo). A loro volta
«il» e «nero» lavorano per «gatto», e «sul» lavora per «muro»: a scuola si
dice che la preposizione *introduce* il complemento, mentre qui dipende dal
nome che accompagna. Le parole sono sei, e le frecce fra una parola e l'altra
sono cinque.

Sopra l'amministratore delegato c'è ancora una casella, che sta fuori dalla
frase ed è il punto da cui il disegno parte. Serve perché anche il capo di
tutti abbia una freccia che lo indica: così ogni parola, nessuna esclusa, ne
riceve esattamente una.

In questo disegno l'ambiguità del binocolo si riduce a una sola domanda, da
ufficio del personale: *per chi lavora «binocolo»?* Se lavora per «visto», è lo
strumento con cui ho guardato; se lavora per «uomo», è un accessorio dell'uomo.
Se una freccia cambia datore di lavoro, il significato della frase si
capovolge.

Quando si lavora su molte lingue insieme si usa questo disegno, e il motivo è
pratico. In italiano si può dire «il gatto nero salta sul muro», ma anche «sul
muro salta il gatto nero», e in altre lingue l'ordine delle parole cambia
ancora di più. Le scatole si costruiscono con delle regole di montaggio,
ciascuna delle quali dice come due pezzi ne formano uno più grande: ad esempio,
un articolo seguito da un nome forma un sintagma nominale. Ogni nuovo ordine
delle parole richiede una regola nuova, perché ogni regola stabilisce anche in
che ordine i pezzi stanno in fila, e quell'ordine è cambiato. Con le frecce
questo non succede: [chi comanda chi resta identico,
e cambia solo il punto della riga in cui le parole sono
scritte]{.pt-matita}.

È una delle ragioni per cui Universal Dependencies, il progetto già incontrato
per le etichette, ha scelto le frecce, come dice il suo stesso nome.
Il progetto annota con gli stessi criteri più di centocinquanta lingue: da una
lingua all'altra cambiano l'ordine, le desinenze e le parole piccole, ma chi
comanda chi si riconosce lo stesso.

La libertà nell'ordine delle parole ha però una conseguenza sul disegno: quando
le parole si mescolano molto, due frecce disegnate sopra la riga possono
incrociarsi, perché ciascuna deve raggiungere il proprio capo, che il
rimescolamento ha portato lontano. Nelle lingue in cui l'ordine delle parole è
rigido succede di rado, in quelle in cui è libero succede spesso. L'incrocio
crea un problema pratico, perché uno dei metodi che costruiscono il disegno,
quello che lavora con una pila, sa tracciare solo frecce che non si incrociano.

`````

`````{tab} Superiore

Un’**analisi a dipendenze** di una frase di $n$ parole è un albero orientato ed
etichettato in cui ogni parola ha esattamente una testa (un solo arco
entrante); la radice, di solito il verbo principale, dipende da un nodo fittizio
*root*; ogni arco porta una relazione grammaticale. Nello schema di Universal
Dependencies {cite}`nivre2016universal`, già incontrato per il POS tagging, le
relazioni principali sono `nsubj` (soggetto), `obj` (oggetto diretto), `det`
(determinante), `amod` (aggettivo modificatore), `case` (preposizione), `obl`
(complemento obliquo) e `nmod` (modificatore nominale). Queste sigle sono
quelle della seconda versione dello schema {cite}`demarneffe2021universal`,
che introduce la distinzione su cui si basa l'esempio del binocolo. Nella
versione precedente l'oggetto diretto si chiamava `dobj`, e `obl` non
esisteva, perché `nmod` copriva entrambi i ruoli.

Rispetto ai costituenti, le dipendenze si adattano meglio alle lingue a ordine
flessibile. L'italiano, ad esempio, ammette «Il binocolo l'ho visto io» o
«Sul muro salta, il gatto nero»: una grammatica a costituenti deve prevedere
regole per ogni permutazione, mentre [l'albero a dipendenze resta *lo stesso*:
cambia solo l'ordine lineare in cui le parole compaiono, non la
struttura]{.pt-matita}. È uno dei motivi per cui il progetto UD ha scelto le
dipendenze come base comune per annotare con gli stessi criteri più di
centocinquanta lingue, dall'italiano al finlandese al giapponese. Il suo
obiettivo dichiarato è una rappresentazione in cui costruzioni simili restino
parallele da una lingua all'altra, nonostante le differenze di ordine, di
morfologia e di parole funzione {cite}`demarneffe2021universal`.

Un arco dalla testa $h$ al dipendente $d$ si dice **proiettivo** se da $h$ si
raggiunge, seguendo gli archi, ogni parola compresa fra $h$ e $d$ nella frase.
Un albero è proiettivo se lo sono tutti i suoi archi, il che equivale a dire
che gli archi, disegnati sopra la frase con la radice compresa, non si
incrociano. Un albero non proiettivo è raro in inglese, e assai più comune
nelle lingue a ordine libero.

`````

La {numref}`fig-alberi-sintassi` mette i due disegni uno accanto all'altro sulla
frase del binocolo, ma ciascuno mostra una lettura diversa.
A sinistra, nelle scatole, «con il binocolo» sta dentro la scatola di «un
uomo», e il binocolo è dell'uomo. A destra, nelle frecce, «binocolo» dipende da
«visto» e non da «uomo», e la lettura è quella opposta, in cui il binocolo è di
chi guarda.

Per passare da una lettura all'altra basta una modifica in ciascun disegno. A
sinistra si estrae la scatola del binocolo da quella dell'uomo e la si aggancia
a quella del verbo: il sintagma preposizionale passa dal sintagma nominale a
quello verbale. A destra si sposta la coda della freccia da «visto» a «uomo», e
la relazione cambia sigla, da `obl` a `nmod`: `obl` sta per «complemento del
verbo» e `nmod` per «modificatore del nome», e sono le due relazioni di
dipendenza che il binocolo può avere, dal verbo principale o dal nome.

```{figure} ../figures/alberi-sintassi.svg
:name: fig-alberi-sintassi
:alt: "La frase Ho visto un uomo con il binocolo analizzata due volte. A sinistra un albero a costituenti in teal, in cui il sintagma preposizionale con il binocolo è contenuto nel sintagma nominale un uomo: la lettura in cui il binocolo è dell'uomo. A destra un grafo a dipendenze in terracotta con archi etichettati aux, obj, det, case, obl sopra le parole, in cui l'arco obl collega visto a binocolo: la lettura in cui il binocolo è di chi guarda."
:width: 100%

La stessa frase ambigua nei due modi di disegnarla: a sinistra i costituenti di
una lettura, a destra le dipendenze dell'altra. La differenza tra le due
letture è un solo aggancio: al nome oppure al verbo. Le sigle del disegno di
sinistra sono le scatole (SN nominale, SV verbale, SP preposizionale, F la
frase intera) e le categorie delle singole parole (DET l'articolo, N il nome, V
il verbo, AUX l'ausiliare, P la preposizione); a destra ogni freccia va dalla
testa al dipendente e porta la sigla della relazione (aux l'ausiliare, obj
l'oggetto, det l'articolo, case la preposizione, obl il complemento del verbo),
e *root* è la casella da cui il disegno parte.
```

In entrambi i formalismi la struttura disegnata è un albero rovesciato, con la
radice in alto. Nell'albero a costituenti la radice è la frase intera, ogni
sintagma è un nodo da cui partono i rami verso le parti che contiene, e le
foglie, che non si scompongono ulteriormente, sono le singole parole.
Nell'albero a dipendenze i nodi sono le parole stesse, la radice è il verbo
principale, e ogni parola ha sopra di sé un solo nodo, la sua testa. Le
espressioni «albero sintattico» e «analisi sintattica» indicano l'uno o
l'altro, a seconda del formalismo.

## L'esplosione degli alberi

Con un solo complemento le letture sono due. Se allunghiamo la
frase in «Ho visto un uomo con il binocolo nel parco», i complementi da
collocare diventano due, e ciascuno si può agganciare a qualcosa che lo
precede: al *vedere*, all’*uomo* o al *binocolo*.

Il vincolo è uno solo: due costituenti, cioè due scatole, o stanno l'uno dentro
l'altro o sono separati, e non si sovrappongono mai a metà. In
termini formali, un'analisi a costituenti è una parentesizzazione ben formata.
Per questo non si può agganciare «nel parco» all'uomo e, nello stesso tempo,
agganciare al vedere «con il binocolo», che sta in mezzo: le due scatole si
incrocerebbero.

Possiamo ora contare le analisi: fissiamo l'aggancio del primo complemento e
proviamo tutti gli agganci possibili del secondo.

Caso A: il binocolo è dell'uomo, cioè «con il binocolo» sta dentro la scatola
di «un uomo». In questo caso «nel parco» si può agganciare in tre modi: al
*vedere* (ho visto nel parco), all’*uomo con il binocolo* (l'uomo col binocolo
che stava nel parco) oppure al *binocolo* (il binocolo del parco, quello in
dotazione). Agganciarlo al solo «uomo», *senza* il binocolo, non aggiunge una
quarta possibilità: «nel parco» si può unire soltanto a una scatola che gli sta
subito accanto, e l'unica scatola dell'uomo che gli sta accanto è «un uomo con
il binocolo», cioè l'aggancio già contato.

Caso B: il binocolo è mio, cioè «con il binocolo» è agganciato al vedere. Ora
«nel parco» si può agganciare in due modi: al *vedere* oppure al
*binocolo*. Non può agganciarsi all’*uomo*, perché per raggiungerlo dovrebbe
scavalcare «con il binocolo», che si trova in mezzo ed è agganciato più in
alto, e le scatole si incrocerebbero.

Le analisi sono dunque cinque, tre nel caso A e due nel caso B, e sono tutte
grammaticalmente lecite. La {numref}`fig-cinque-letture-binocolo` le mostra
una sotto l'altra, insieme a una sesta combinazione, quella che il vincolo
delle scatole esclude.

```{figure} ../figures/cinque-letture-binocolo.svg
:name: fig-cinque-letture-binocolo
:alt: La frase «ho visto / un uomo / con il binocolo / nel parco», spezzata in quattro riquadri, ripetuta su sei righe. Sopra ogni riga, delle graffe disegnate a scaletta segnano le scatole. Le prime cinque righe sono le cinque analisi lecite: nelle prime tre «con il binocolo» sta in una scatola insieme a «un uomo», cioè il binocolo è dell'uomo; nelle ultime due sta in una scatola che parte da «ho visto», cioè il binocolo è di chi guarda. In tutte e cinque le graffe o si contengono o restano separate. L'ultima riga, segnata con una croce, ha due graffe tratteggiate che si tagliano a vicenda: è la combinazione che le scatole non permettono.
:width: 100%

I cinque modi di inscatolare le stesse nove parole, con la frase spezzata nei
suoi quattro pezzi. Nelle prime tre «con il binocolo» finisce in una scatola
insieme a «un uomo», e il binocolo è dell'uomo; nelle altre due la scatola
parte da «ho visto», e il binocolo è di chi guarda. In tutte e cinque le
scatole o si contengono o restano separate: l'ultima riga fa vedere la
combinazione che questo vieta, due scatole che si tagliano a vicenda.
```


Se si aggiunge anche «dalla finestra», le analisi salgono a 14, e con altri
complementi a 42, 132, 429… Sono i **numeri di Catalan**, dal nome del
matematico belga Eugène Catalan, che li studiò nell'Ottocento, e rispondono a
una domanda che ricorre spesso: in quanti modi si può mettere fra parentesi una
sequenza di elementi? È esattamente il nostro problema: inscatolare le parole
equivale a metterle fra parentesi.

Questi numeri crescono in fretta: a ogni complemento in più il numero di alberi
si moltiplica per un fattore che aumenta (due e mezzo, quasi tre, tre, poco più
di tre) e si avvicina a quattro. Proseguendo, con sei complementi gli alberi
sono 429, poi 1.430, 4.862, e con nove si arriva a 16.796. Nove complementi in
una frase sono molti ma non impossibili, e le analisi grammaticalmente lecite
sono già sedicimila. Al fenomeno è dedicato un articolo di riferimento
{cite}`church1982coping`, con un titolo emblematico e a sua volta ambiguo:
*Coping with syntactic ambiguity or how to put the block in the box on the
table*, in italiano «come mettere il blocco nella scatola sul tavolo». Il
tavolo sostiene la scatola, oppure è sul tavolo che va messo il blocco?

[Una frase di giornale può avere *migliaia* di alberi grammaticalmente
leciti]{.pt-matita}, quasi tutti assurdi per un lettore umano ma impeccabili
per la grammatica, che non ne valuta la plausibilità; e nessun parser può
elencarli uno per uno. Servono allora due accorgimenti. Il primo è condividere
le parti comuni a molte analisi, risolvendo una volta sola ogni parte che
servirà più volte e conservandone il risultato: è la programmazione dinamica,
già incontrata con la griglia della distanza di edit e con l'algoritmo di
Viterbi.

Il secondo accorgimento è scegliere fra le analisi, e nella forma più semplice
la scelta si fa contando. In un insieme di frasi già analizzate a mano si conta
quante volte è stata usata ciascuna regola di montaggio, rispetto alle altre
regole che costruiscono lo stesso tipo di blocco, e questa frequenza diventa la
probabilità della regola. La probabilità di un albero è il prodotto delle
probabilità delle sue regole, e fra tutti gli alberi si sceglie il più
probabile. Una grammatica fatta così si chiama **grammatica context-free
probabilistica** (PCFG).

Le probabilità di una PCFG, però, sono associate alle regole, e le regole
parlano di categorie, non di parole. Le due letture del binocolo usano le
stesse parole, e a distinguerle restano le sole regole che agganciano un
complemento al verbo o al nome. La PCFG sceglie l'aggancio in base alle
frequenze di quelle regole, e darebbe lo stesso verdetto anche a «con il
cappello», che non può essere lo strumento con cui si guarda: sbaglia proprio
nei casi in cui a decidere sono le parole.
Per questo, al posto dei conteggi, si può usare una rete neurale, che tiene
conto anche delle parole e non solo delle categorie.

## Costruire l'albero senza provarle tutte

Per costruire l'albero dominano due strategie classiche, una per ciascuno dei
due disegni: la prima costruisce le scatole, la seconda le frecce. Di entrambe
vediamo l'idea, il costo e il compromesso fra velocità e precisione.

`````{tab} Elementare

Sul tavolo c'è un mosaico a metà. Due tessere che combaciano formano un'isola,
cioè una scatola di parole già chiusa; un'altra coppia ne forma un'altra, e le
isole, quando sono pronte, si uniscono fra loro. Il primo metodo costruisce la
frase in questo modo, e si chiama **CKY** dalle iniziali di Cocke, Kasami e
Younger, che negli anni Sessanta lo scoprirono ciascuno per conto proprio.
Prima mette insieme tutti i tratti lunghi due parole («un uomo», «il
binocolo»), poi quelli di tre («con il binocolo»), poi quelli di quattro, e a
ogni passaggio unisce due isole già montate.

Un'isola montata non si smonta più: CKY analizza «il binocolo» una volta sola,
anche se poi servirà a dieci letture diverse. È lo stesso risparmio del
navigatore di Viterbi, applicato ai tratti di frase invece che alle parole.
Questo metodo richiede tempo, ma in cambio non sbaglia mai per fretta: poiché
monta tutte le isole possibili, l'albero giusto, se la grammatica lo prevede,
sul tavolo c'è di sicuro.

Il tavolo però si riempie, e si può calcolare di quanto. Metti in fila quattro
parole: le isole da provare, una per ogni scelta del punto in cui cominciare e
del punto in cui finire, sono dieci. Con otto parole diventano trentasei, quasi
quattro volte tante. Inoltre ogni isola va provata in tutti i punti in cui la
si può tagliare in due pezzi più piccoli: un tratto di quattro parole ne ha
tre, uno di otto ne ha sette, circa il doppio. Se la frase diventa lunga il
doppio, quindi, il lavoro sul tavolo diventa circa otto volte tanto, cioè
quattro volte per due.

Il secondo metodo è un gioco di carte. Le parole della frase arrivano una alla
volta, nel loro ordine, e accanto c'è una **pila** di carte scoperte, di cui si
vedono solo le due in cima. A ogni turno si fa una sola mossa, scelta fra
tre.

1. Prendi: la parola successiva della frase va in cima alla pila.
2. Collega verso sinistra: fra le due carte in cima comanda quella di sopra, e
   quella di sotto esce dal tavolo.
3. Collega verso destra: al contrario, comanda quella di sotto ed esce
   quella di sopra.

I nomi delle mosse si riferiscono alla frase e non alla pila: «sinistra» vuol
dire che la freccia, disegnata sopra la riga, punta all'indietro, verso la
parola arrivata prima.

Ecco una partita intera, sulla frase «Maria porta il pane». Prendi «Maria» e
poi «porta»: comanda la carta di sopra, quindi colleghi verso sinistra, ed esce
«Maria». Prendi «il» e poi «pane»: di nuovo comanda la carta di sopra,
colleghi verso sinistra, ed esce «il». Ora in cima ci sono «porta» e, sopra,
«pane», e questa volta comanda la carta di sotto: colleghi verso destra, ed
esce «pane». Una carta collegata esce di scena perché il suo posto
nell'organigramma è ormai deciso. Quando le parole sono finite, sulla pila
resta una carta sola, «porta», il capo di tutti, e l'albero è completo.

A giocare è qualcuno che ha visto migliaia di frasi già analizzate a mano.
Guarda le due carte in cima e quante parole restano da prendere, e sceglie la
mossa senza pensarci a lungo. Bastano due mosse per parola e una sola passata
sulla frase, quindi la partita finisce in fretta.

[Una carta uscita dal tavolo, però, non ci torna più]{.pt-matita}. Se alla
terza parola si sbaglia un collegamento, l'errore resta fino all'ultima: è il
difetto di ogni scelta greedy («avida»), compresa quella incontrata nella
traduzione. Il rimedio è tenere aperte tre o quattro partite invece di una, e
scartare alla fine quelle andate peggio.

Il gioco ha anche un limite nel disegno: le frecce che produce non si
incrociano mai. Nelle lingue in cui le parole si spostano con libertà,
due frecce che si scavalcano sono comuni, e lì il gioco sbaglia per forza. Per
evitarlo gli si concede una quarta mossa, che rimette sotto la carta di sopra e
cambia così l'ordine in cui le parole si incontrano.

Esiste poi un altro metodo, che non usa le carte e lavora come l'ufficio del
personale: dà un voto a ogni possibile coppia di capo e impiegato fra le parole
della frase, e cerca fra tutti gli organigrammi, compresi quelli con frecce
incrociate, quello con il voto totale più alto. Costa di più, ma di solito
sbaglia meno, soprattutto sulle frasi lunghe.

`````

`````{tab} Superiore

**CKY.** Il nome viene dalle iniziali di Cocke, Kasami e Younger, che negli
anni Sessanta arrivarono all'algoritmo ciascuno per conto proprio
{cite}`jurafsky2026speech`. L'algoritmo richiede la grammatica in *forma
normale di Chomsky*, con regole binarie $A \to B\,C$ o lessicali $A \to
w$. Ogni CFG che non generi la stringa vuota può essere convertita in questa
forma, anche se la conversione aumenta la dimensione $|R|$ dell'insieme di
regole, che compare nel costo di CKY.

Il numero di alberi binari su $n$ foglie è il numero di Catalan
$C_{n-1} = \frac{1}{n}\binom{2(n-1)}{n-1}$, dove le foglie non sono le parole
ma i pezzi da mettere fra parentesi (il verbo, il sintagma nominale e un
sintagma preposizionale per ogni complemento). Questo numero cresce come
$4^{n}$ a meno di un fattore polinomiale, e l'enumerazione degli alberi è
impraticabile. Al suo posto CKY riempie una tabella triangolare
indicizzata dagli intervalli della frase: $T[i,j]$ è l'insieme delle categorie
che possono coprire le parole dalla posizione $i$ alla posizione $j$ esclusa,
e le celle si calcolano dagli intervalli più corti a quelli più lunghi. Il caso
base sono gli intervalli di una parola sola, che si riempiono con le regole
lessicali ($A \in T[i, i+1]$ se $A \to w_i \in R$); per gli intervalli più
lunghi vale la ricorrenza

$$
T[i,j] = \big\{\, A \;:\; A \to B\,C \in R,\ \exists\,k,\;
B \in T[i,k],\ C \in T[k,j] \,\big\},
$$

dove $k$ scorre sui punti di taglio interni all'intervallo e $R$ è l'insieme
delle regole. Le celle sono $O(n^2)$, e ciascuna prova $O(n)$ tagli per ognuna
delle $|R|$ regole, per un costo totale di $O(n^3\,|R|)$, contro la crescita
esponenziale del numero di alberi espliciti. La stessa ricorrenza, con somme al
posto delle unioni, *conta* gli alberi: è la versione contabile di CKY, che
applicata alla frase del binocolo ne restituisce il numero di analisi. Con
probabilità sulle regole e
massimi al posto delle somme restituisce invece l'albero più probabile: è
l'algoritmo di Viterbi, esteso dai prefissi agli intervalli.

Una PCFG (*probabilistic context-free grammar*) associa a ogni regola $A \to
\alpha$ una probabilità $P(A \to \alpha)$, con $\sum_\alpha P(A \to \alpha) =
1$ per ogni $A$, e la probabilità di un albero è il prodotto delle probabilità
delle sue regole. Su un treebank la stima di massima verosimiglianza di queste
probabilità è la frequenza relativa $C(A \to \alpha)/C(A)$. Il limite del
modello è l'ipotesi di indipendenza: la probabilità di una regola non dipende
né dal contesto in cui la si applica né dalle parole. Per questo una PCFG
semplice sbaglia l'attacco del sintagma preposizionale, che dipende dalle
parole («binocolo» o «cappello»).

I parser a costituenti si valutano con le misure PARSEVAL: precisione,
richiamo ed $F_1$ calcolati sui costituenti etichettati (intervallo di parole
e categoria) che l'albero prodotto ha in comune con quello annotato.

**Parsing a transizioni.** Per le dipendenze le strategie principali sono due.
La prima, detta *shift-reduce*, costruisce l'albero con una sequenza di mosse
scelte da un classificatore: [è lineare nella lunghezza della frase, ma una
mossa sbagliata non si corregge]{.pt-matita}. Lo stato del parser, detto
configurazione, è una terna (pila $\sigma$, buffer $\beta$, archi
$\mathcal{A}$), e le mosse della variante *arc-standard* sono tre: `shift`,
che sposta la parola successiva dal buffer alla pila; `left-arc` e
`right-arc`, che creano un arco etichettato tra le due parole in cima alla
pila e rimuovono quella delle due che fa da dipendente. Nella configurazione
finale il buffer è vuoto e sulla pila resta la sola radice; una frase di
$n$ parole ci arriva in circa $2n$ mosse, con un costo lineare.

Il classificatore decide la mossa guardando la configurazione corrente. A
partire dal lavoro di Chen e Manning {cite}`chen2014fast`, che segna la svolta
neurale, i tratti simbolici sono sostituiti dagli embedding delle parole che si
trovano su pila e buffer, dati in ingresso a un MLP. La decodifica greedy
propaga gli errori, e la beam search e i modelli globali attenuano il problema.
Valutato sull'inglese del Penn Treebank convertito in dipendenze (il treebank
originale è a costituenti, e la conversione è un passaggio a parte), il loro
parser raggiunge il 92% di **UAS** (*unlabeled attachment score*, la quota di
parole agganciate alla testa giusta) e analizza più di mille frasi al secondo.
La variante arc-standard produce soltanto alberi proiettivi, quindi sulle
lingue a ordine libero sbaglia per costruzione gli archi che si incrociano; una
quarta mossa, `swap`, li recupera riordinando pila e buffer
{cite}`nivre2009non`.

La seconda strategia è il parsing **basato su grafi**: si assegna un punteggio
$s(h, d)$ a ogni arco possibile dalla testa $h$ al dipendente $d$, e si cerca
l'albero di punteggio massimo. Nel caso proiettivo lo si trova con l'algoritmo
di Eisner in $O(n^3)$, nel caso generale con quello di Chu–Liu/Edmonds in
$O(n^2)$ {cite}`mcdonald2005non`. Questo approccio costa più del parsing a
transizioni ed è in genere più accurato, soprattutto sulle frasi lunghe, dove
le teste stanno lontane dai dipendenti {cite}`jurafsky2026speech`. Con i
punteggi prodotti da una BiLSTM e da un prodotto biaffine raggiunge, sullo
stesso Penn Treebank, il 95,7% di UAS e il 94,1% di **LAS**
{cite}`dozat2017deep`; il LAS (*labeled attachment score*) considera corretta
una parola solo se sono giuste sia la testa sia l'etichetta della relazione. I
parser a grafo con punteggi biaffini sono la famiglia a cui appartengono i
sistemi migliori nelle campagne di valutazione su Universal Dependencies.

`````

## Contare le analisi con CKY

Il programma che conta le analisi usa sei regole di montaggio, ciascuna delle
quali dice come due pezzi ne formano uno più grande. «Un articolo seguito da un
nome forma un sintagma nominale» è una di queste regole. Un'altra, «un
sintagma nominale seguito da un sintagma preposizionale forma un sintagma
nominale più grande», è quella che genera l'ambiguità del binocolo, perché
permette a «con il binocolo» di entrare dentro «un uomo». Sei regole di questo
tipo bastano per la nostra frase. Prima dei treebank, le grandi raccolte di
frasi già analizzate, tutte le grammatiche si scrivevano a mano in questo modo,
regola per regola, ed erano opera di linguisti in carne e ossa.

La versione «contabile» di CKY richiede poche righe di codice: le sei regole,
un elenco di parole con la loro categoria e una tabella che, invece di
memorizzare gli alberi, si limita a contarli. Nel programma il secondo
complemento è «con il cappello», e non «nel parco» come nel conto fatto a mano,
perché il vocabolario giocattolo conosce una sola preposizione, «con». La
frase cambia, ma la sua forma resta la stessa, e infatti il numero di analisi
che si ottiene è lo stesso.

```python
# Grammatica giocattolo: ogni regola unisce esattamente due pezzi (6 regole + lessico)
lessico = {
    "ho": {"AUX"}, "visto": {"V"}, "un": {"DET"}, "il": {"DET"},
    "uomo": {"N"}, "binocolo": {"N"}, "cappello": {"N"},
    "gatto": {"N"}, "con": {"P"},
}
regole = [                    # A -> B C
    ("SN", "DET", "N"),       # "un uomo", "il binocolo"
    ("SP", "P",   "SN"),      # "con il binocolo"
    ("SN", "SN",  "SP"),      # attacco al nome: l'uomo HA il binocolo
    ("SV", "V",   "SN"),      # "visto un uomo"
    ("SV", "SV",  "SP"),      # attacco al verbo: ho guardato COL binocolo
    ("F",  "AUX", "SV"),      # "ho" + sintagma verbale
]

def conta_alberi(parole):
    n = len(parole)
    # tab[i][j] = {categoria: quanti alberi coprono parole[i:j]}
    tab = [[{} for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(parole):
        for cat in lessico[w]:
            tab[i][i + 1][cat] = 1
    for lung in range(2, n + 1):          # intervalli dal corto al lungo
        for i in range(n - lung + 1):
            j = i + lung
            for k in range(i + 1, j):     # punto di taglio
                for A, B, C in regole:
                    if B in tab[i][k] and C in tab[k][j]:
                        tab[i][j][A] = (tab[i][j].get(A, 0)
                                        + tab[i][k][B] * tab[k][j][C])
    return tab[0][n].get("F", 0)

print(conta_alberi("ho visto un uomo con il binocolo".split()))        # 2
print(conta_alberi(
    "ho visto un uomo con il binocolo con il cappello".split()))       # 5
print(conta_alberi(
    "ho visto un uomo con il binocolo con il cappello con il gatto".split()))
```

```text
2
5
14
```

Il programma trova le due letture del binocolo. Con il secondo complemento le
analisi diventano cinque, il numero di Catalan successivo, e fra queste c'è
anche quella in cui è il *binocolo* a indossare il cappello. La grammatica
genera questa combinazione senza esitazione, perché [dice solo che cosa si
può montare, non che cosa ha senso]{.pt-matita}: scartare le combinazioni
assurde è compito delle probabilità imparate su frasi reali, o di una rete
neurale. Con un terzo complemento, «con il gatto», le analisi sono già
quattordici.

## Da dove vengono gli alberi: i treebank

A insegnare ai modelli quali sono gli alberi corretti sono delle persone. Un
**treebank** è un corpus in cui ogni frase è accompagnata dal suo albero
sintattico, tracciato e ricontrollato da annotatori esperti. Costruirne uno è
un lavoro linguistico lento e prezioso, e l'arrivo dei treebank ha segnato uno
spartiacque nell'NLP. Per
decenni il riferimento è stato il **Penn Treebank** {cite}`marcus1993building`,
costruito all'Università della Pennsylvania a partire dal 1989 e distribuito ai
ricercatori attraverso il Linguistic Data Consortium. Contiene oltre quattro
milioni e mezzo di parole etichettate per categoria grammaticale e un nucleo di
circa un milione di parole, tratte da articoli del *Wall Street Journal*,
annotato con alberi a costituenti.

Per vent'anni i parser hanno ricavato dalle decine di migliaia di frasi di quel
nucleo la frequenza di ciascuna regola di montaggio, e hanno imparato così a
scegliere fra le molte analisi possibili. In questo modo [la grammatica ha
smesso di essere scritta a mano, regola per regola, ed è diventata qualcosa che
si *conta nei dati*]{.pt-matita}.

Il progetto Universal Dependencies ha esteso l'operazione su scala mondiale,
con le frecce al posto delle scatole. Per l'italiano il treebank di riferimento
è ISDT (*Italian Stanford Dependency Treebank*): circa quattordicimila frasi,
nate unendo risorse costruite negli anni da gruppi di Torino e di Pisa. Sugli
alberi dei treebank si addestrano i parser, un tempo con le probabilità
sulle regole, oggi con le reti neurali.

## La sintassi al tempo dei modelli giganti

I grandi modelli linguistici (in sigla LLM, *large language model*) non
eseguono un'analisi sintattica esplicita. Un modello addestrato a prevedere la
parola successiva non costruisce alberi mentre legge, e il suo addestramento
non glielo richiede. Se gli si domanda un albero, lo scrive come qualunque altro
testo, senza garanzia che sia ben formato.

Eppure esiste un filone di studi che guarda all'interno di questi modelli, e si
chiama *probing* («sondaggio»). Mentre un modello come BERT
{cite}`devlin2019bert` legge una frase, ogni suo strato produce per ogni parola
un vettore di centinaia di numeri, le *attivazioni*, che descrivono lo stato in
cui quella frase mette il modello.

Il probing congela il modello, raccoglie le attivazioni di uno strato su un
insieme di frasi annotate e addestra su di esse una **sonda**: un modello
piccolo che deve ricavarne una proprietà, come la categoria di ogni parola o la
sua posizione nell'albero. Di solito la sonda è una semplice trasformazione
lineare (una moltiplicazione per una matrice, come lo strato lineare del
tagger), o poco più. Deve restare piccola perché una rete grande imparerebbe il
compito per conto suo, e allora l'esperimento non direbbe niente del modello.
Se invece una sonda piccola ci riesce, la spiegazione più semplice è che
l'informazione fosse già presente nelle attivazioni, e che alla sonda sia
bastato leggerla.

La spiegazione più semplice, però, non è l'unica, e Hewitt e Liang
{cite}`hewitt2019control` hanno mostrato perché. Assegnano a ogni parola del
vocabolario un'etichetta casuale, scelta una volta per tutte e priva di
qualunque senso grammaticale («gatto» riceve sempre la 7, «muro» sempre la 3),
e addestrano la stessa sonda a riprodurla. Sui vettori di un modello di
linguaggio una sonda lineare ci riesce in buona parte, e una sonda un po’ più
grande quasi del tutto, perché per riuscirci basta riconoscere la parola. Il
loro controllo confronta allora la riuscita della sonda sul compito vero con
quella sul compito a etichette casuali: solo la differenza fra le due
indica quanto la sonda legge davvero nelle attivazioni, invece di imparare a
memoria il vocabolario. Il metodo è descritto per esteso nella
{doc}`sezione sull'interpretabilità
</Interpretabilita/attribuzione-e-meccanicistica>`.

Hewitt e Manning {cite}`hewitt2019structural` applicano il probing alla
sintassi: cercano una trasformazione lineare delle attivazioni in cui il
quadrato della distanza fra due parole approssimi la loro distanza nell'albero
a dipendenze, cioè il numero di frecce che le separano. In «il gatto nero salta
sul muro», «nero» dista una freccia da «gatto» e due da «salta». Dalle distanze
ricostruite si risale a un albero. Con lo strato migliore di BERT-large, questo
albero ha in comune con quello annotato l’82,5% delle frecce, senza contarne il
verso, contro il 48,9% di un albero che lega semplicemente ogni parola alla
successiva; eppure nessuno ha mai mostrato quegli alberi al modello. [È un
indizio che qualcosa di simile alla struttura sintattica si formi da sé durante
l'addestramento]{.pt-matita}, non la prova che il modello la usi come farebbe
un linguista.

Il parsing esplicito, intanto, non è stato abbandonato. Serve alla linguistica,
che, disponendo di tante lingue annotate con gli stessi criteri, può finalmente
confrontare le grammatiche del mondo contando, invece che per impressione.
Serve ad alcuni sistemi di correzione grammaticale, dove per segnalare un
errore (un soggetto che non concorda con il verbo) bisogna sapere
quale parola regge quale. Serve infine alle lingue di cui esiste poco testo:
per queste mancano i miliardi di parole che un modello gigante richiede, mentre
un treebank di qualche migliaio di frasi è alla portata di un gruppo di
annotatori.

La struttura sintattica, inoltre, si valuta con una misura più semplice di
quelle che servono per il dialogo. Si prende una frase di cui qualcuno ha già
disegnato l'albero giusto, la si confronta con l'albero prodotto dalla
macchina, e si conta la quota di parole agganciate alla testa corretta: è
l'UAS. Se si richiede anche la relazione giusta, si conta la quota di parole
con testa e relazione corrette: è il LAS. La misura presuppone che l'albero
giusto sia uno solo, e qui di solito lo è, con un margine di incertezza:
su qualche freccia nemmeno gli annotatori sono d'accordo fra loro. Nel
{doc}`dialogo <dialogo-chatbot>`, invece, le risposte accettabili sono molte,
e la valutazione diventa un problema a sé.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- L'ambiguità di «Ho visto un uomo con il binocolo» non dipende dalle parole
  né dal ruolo grammaticale di ciascuna: le etichette del POS tagging
  sono identiche nelle due letture. Dipende da come le parole si raggruppano:
  «con il binocolo» si può attaccare all'uomo o al vedere.
- Le scatole del trasloco: certi gruppi di parole viaggiano insieme, e lo si
  scopre con due prove da fare a orecchio, cioè sostituire il gruppo con una
  parola sola e spostarlo tutto intero. Le scatole stanno dentro altre scatole,
  fino alle singole parole, e una scatola può stare dentro una dello stesso
  tipo: per questo pochi modi di inscatolare, riusati, bastano a costruire
  frasi lunghe quanto si vuole, comprese quelle che nessuno ha mai pronunciato.
- L’organigramma: la stessa struttura si può disegnare con delle frecce, in
  cui ogni parola ha un solo capo e il verbo principale sta in cima.
  L'ambiguità del binocolo si riduce allora a una sola domanda: per chi lavora
  «binocolo»? Le frecce si adattano meglio alle lingue che spostano le parole
  con libertà, come l'italiano, e sono il modo in cui sono annotate più di
  centocinquanta lingue.
- Con le scatole o con le frecce, il disegno che si ottiene si chiama albero.
  Con le scatole in cima c'è la frase intera e le parole sono le foglie; con
  le frecce ogni parola è un nodo, il verbo principale comanda su tutti, e
  sopra di lui resta una sola casella che non è una parola, quella da cui il
  disegno parte.
- Il numero di alberi possibili esplode: due con un complemento, cinque con
  due, poi 14, 42, 132. Nessun programma può elencarli tutti; per questo un
  parser ne condivide le parti comuni (lo stesso accorgimento della griglia
  della distanza di edit e del navigatore di Viterbi) e poi ne sceglie uno, con
  delle probabilità o con una rete.
- I modi di costruire l'analisi sono due. Il mosaico monta prima i pezzi corti
  e poi li unisce: è sicuro, ma costoso. La pila legge da sinistra a destra e
  decide mossa per mossa: è velocissima, ma non torna sulle proprie scelte, e
  il rimedio, già visto per la traduzione, è tenere aperte più alternative. Da
  sola, la pila non sa tracciare frecce che si incrociano: per quelle serve una
  mossa in più, oppure un metodo che dà un voto a ogni freccia.
- A insegnare gli alberi giusti sono delle persone: i *treebank* sono raccolte
  di testi in cui ogni frase è stata analizzata a mano, e da queste raccolte i
  programmi imparano. Per l'italiano il treebank di riferimento è ISDT, con
  circa quattordicimila frasi.
- I modelli giganti non analizzano la frase mentre la leggono, e nessuno
  glielo ha insegnato; se glielo si chiede, scrivono un albero come qualunque
  altro testo, senza garanzia che sia ben costruito. Esaminando il loro
  interno con una sonda piccola, però, si ritrova qualcosa che somiglia
  all'analisi logica, a condizione di controllare che la sonda non stia
  soltanto riconoscendo le parole. È un indizio, non una prova.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L'ambiguità di «Ho visto un uomo con il binocolo» è strutturale: le
  etichette POS sono identiche nelle due letture, e a cambiare è l’*attacco*
  del sintagma preposizionale, al nome o al verbo.
- I costituenti raggruppano le parole in sintagmi annidati, riconoscibili con
  le prove di sostituzione e di spostamento. Il formalismo è la grammatica
  context-free, con regole di riscrittura e alberi di derivazione: nasce con le
  grammatiche a struttura sintagmatica di Chomsky (1956), e riceve il nome e la
  posizione nella gerarchia nel 1959.
- Le dipendenze collegano ogni parola alla sua testa con una relazione
  etichettata (`nsubj`, `obj`, `obl`…); si adattano bene alle lingue a ordine
  flessibile come l'italiano e sono lo standard di Universal Dependencies. Un
  albero è proiettivo se i suoi archi, disegnati sopra la frase, non si
  incrociano; nelle lingue a ordine libero spesso non lo è.
- Il numero di alberi possibili cresce come i numeri di Catalan (2, 5, 14,
  42, 132…), e nessun parser può enumerarli.
- CKY è un algoritmo di programmazione dinamica sugli intervalli, di costo
  $O(n^3\,|R|)$ con $|R|$ regole, analogo a Viterbi; con una PCFG restituisce
  l'albero più probabile, e il suo limite è l'indipendenza dalle parole. Il
  parsing a transizioni costruisce l'albero a dipendenze in tempo lineare, con
  mosse shift-reduce scelte da un classificatore neurale, ma senza `swap`
  produce solo alberi proiettivi; il parsing basato su grafi costa di più
  ed è in genere più accurato.
- I parser si addestrano sui treebank: il Penn Treebank per i costituenti, le
  UD (per l'italiano, ISDT) per le dipendenze. I parser a costituenti si
  valutano con PARSEVAL, quelli a dipendenze con UAS e LAS.
- I LLM non costruiscono alberi mentre leggono, e su richiesta generano un
  albero come semplice testo, senza garanzia che sia ben formato. Tuttavia il
  probing suggerisce che una parte della struttura sintattica emerga nelle loro
  rappresentazioni, a patto di controllare con compiti a etichette casuali che
  la sonda non stia solo memorizzando. Il parsing esplicito resta utile
  alla linguistica, ad alcuni sistemi di correzione grammaticale e alle lingue
  con scarse risorse.
```
`````

Con le etichette del POS tagging e gli alberi del parsing, una macchina può
stabilire chi fa che cosa a chi all'interno di una singola frase. Il problema
successivo nasce quando più frasi si susseguono in un'interazione: conservare
lo stato della conversazione da un turno all'altro è il compito del
{doc}`dialogo tra persone e macchine <dialogo-chatbot>`.
