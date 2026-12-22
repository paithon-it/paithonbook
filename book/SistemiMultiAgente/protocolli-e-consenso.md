---
titolo_ricerca: "Consenso tra agenti: voto, dibattito e generali bizantini"
descrizione: "Come più agenti si mettono d'accordo: atti linguistici, voto con
  il teorema di Condorcet, dibattito e che cosa fare quando qualcuno mente."
---
# Mettersi d'accordo: dire, votare, diffidare

Il sindaco che dice «vi dichiaro marito e moglie» non sta descrivendo un
matrimonio: lo sta celebrando. L'osservazione sembra ovvia non appena qualcuno
la formula. A formularla fu il filosofo del linguaggio John Langshaw Austin, in
un ciclo di lezioni tenuto a Harvard nel 1955 e pubblicato in volume solo dopo
la sua morte. Il titolo contiene già la tesi: *How to Do Things with Words*,
cioè come fare cose con le parole. Alcune frasi descrivono il mondo, come
«piove», e di queste ha senso chiedersi se siano vere o false. Altre non lo
descrivono, ma lo cambiano. La frase «prometto di venire domani» non è né vera
né falsa, perché crea un impegno che un istante prima non esisteva. Austin
chiamò queste frasi **enunciati performativi** (*performative utterances*). Da
qui è nata la teoria degli atti linguistici, la parte della pragmatica (la
branca della linguistica che studia l'uso delle parole) che si occupa di ciò
che le parole *fanno*, oltre che di ciò che dicono.

Questa teoria è utile a chi progetta i protocolli di comunicazione fra agenti.
Quando due agenti si scambiano un messaggio, chiedersi che cosa vi sia scritto
è la domanda meno interessante; [quella che conta è «che cosa fa questo
messaggio»]{.pt-matita}: se apre un impegno o ne chiude uno, se chiede,
propone o rifiuta. Subito dopo si pone una seconda domanda, che con un agente
solo non si presenta: quando le risposte degli agenti non coincidono, chi
decide? Alla prima domanda si risponde con messaggi che dichiarano il proprio
tipo; alla seconda la risposta più ovvia è il voto di maggioranza. Il voto,
però, si basa su un'ipotesi, l'indipendenza degli errori, che fra copie dello
stesso modello non vale quasi mai.

## Atti linguistici e performative

Cominciamo dalla forma dei messaggi. In un sistema multi-agente il testo che
passa da un partecipante all'altro è un atto comunicativo e, come ogni atto, ha
un *tipo*: informare, chiedere, impegnarsi, rifiutare.

```{figure} ../figures/anatomia-agente-ai.svg
:name: fig-ciclo-percezione-azione
:alt: "Ciclo chiuso in quattro stazioni disposte ad anello: percezione, decisione, azione e osservazione, unite l'una alla successiva da quattro frecce, e al centro dell'anello la memoria. L'iterazione ricomincia dalla percezione."
:width: 84%

Il ciclo del singolo agente, prima di metterne insieme molti: percezione,
decisione, azione e osservazione dell'effetto, con al centro la memoria che
porta lo stato da un'iterazione alla successiva. Ogni partecipante a un
protocollo è uno di questi cicli: i messaggi entrano dalla percezione ed escono
dall'azione.
```

Prima di esaminare i messaggi è utile richiamare il singolo agente descritto
nella {doc}`sezione sul ciclo dell'agente </Agenti/agenti-e-tool-use>` e
disegnato in {numref}`fig-ciclo-percezione-azione`, perché tutto ciò che segue
è costruito a partire da lui. Ogni partecipante a un protocollo è uno di questi
cicli: i messaggi che riceve entrano dalla stazione «percezione», e quelli che
invia escono dalla stazione «azione». Per un agente, quindi, parlare è una
forma di azione.

`````{tab} Elementare

Sul frigorifero sono attaccati tre biglietti. Sul primo c'è scritto «il latte
è finito», sul secondo «compra il latte», sul terzo «il latte lo prendo io
tornando». Tutti e tre parlano della stessa cosa, con quasi le stesse parole,
ma hanno tre funzioni diverse: il primo dà una notizia, il secondo affida un
compito a chi legge, con il terzo è chi scrive a prendersi quel compito.

La differenza si vede la mattina dopo, se il latte manca ancora. Con il primo
biglietto nessuno ha sbagliato, perché era soltanto un'informazione. Con il
secondo hai sbagliato tu, che dovevi comprarlo. Con il terzo ha sbagliato chi
l'ha scritto, che si era impegnato a prenderlo. L'argomento è lo stesso, le
responsabilità sono tre e diverse fra loro, e a stabilirle non è l'argomento
ma il *tipo* di biglietto. Solo se il tipo è scritto sul biglietto, invece di
essere lasciato all'interpretazione di chi legge, a fine giornata si può dire
se qualcuno è venuto meno a un compito o a un impegno.

Anche gli sbagli sono di due specie diverse. Il biglietto «il latte è finito»,
scritto mentre nel frigorifero c'è un litro pieno, è semplicemente falso. Il
biglietto «compra il latte» attaccato al frigorifero di un vicino non contiene
niente di falso, eppure non vale: quel vicino non era tenuto a fare la spesa
per te, e domani nessuno potrà rimproverargli niente. Il biglietto falso lo
scopre chi apre il frigorifero; il biglietto che non vale lo riconosce chi
guarda su quale frigorifero è attaccato.

`````

`````{tab} Superiore

Austin distingue tre livelli in ogni enunciato: l'atto **locutorio** (dire
qualcosa di sensato), quello **illocutorio** (ciò che si compie *nel* dirlo:
promettere, ordinare, asserire) e quello **perlocutorio** (l'effetto ottenuto
*col* dirlo: convincere, spaventare). Il livello che ci interessa è il
secondo. John Searle lo formalizza scomponendo ogni enunciato in due
coordinate indipendenti, $F(P)$: la **forza illocutoria** $F$ e il **contenuto
proposizionale** $P$. «Chiuderò la porta», detto come previsione, e «prometto
di chiudere la porta» hanno lo stesso $P$ (che chi parla chiuda la porta) e
differiscono per $F$, e non c'è modo di ricavare $F$ da $P$: le due coordinate
sono ortogonali.

Searle raggruppa poi le forze in cinque classi: gli assertivi (impegnano chi
parla sulla verità di $P$), i direttivi (tentano di far fare qualcosa a chi
ascolta), i commissivi (impegnano chi parla a un'azione futura), gli
espressivi e le dichiarazioni (che modificano il mondo per il solo fatto di
essere pronunciate da chi ne ha l'autorità). Austin parlava di condizioni di
felicità (*felicity conditions*) {cite}`austin1962how`, e Searle le ordina in
regole di quattro specie {cite}`searle1969speech`. Le regole sul contenuto
proposizionale dicono che cosa l'atto può riguardare (una promessa riguarda un
atto futuro di chi parla). Le regole preparatorie dicono in quali circostanze
l'atto ha senso: per una promessa, chi la riceve preferisce che l'atto sia
compiuto, e non è ovvio che sarebbe compiuto comunque; per un ordine, chi lo
dà ha autorità su chi lo riceve. La regola di sincerità chiede che chi
promette intenda farlo, e quella essenziale stabilisce che pronunciare la
frase *conta come* assumersi l'obbligo.

Un ordine dato a chi non è tenuto a obbedire viola una condizione preparatoria
ed è nullo, anche se non contiene niente di falso. La distinzione fra «falso»
e «nullo» è utile in un sistema distribuito: un contenuto sbagliato è un
problema di merito, un atto mal formato è un problema di protocollo, e i due
si diagnosticano in modi diversi. Nelle ultime lezioni Austin stesso abbandona
la contrapposizione fra enunciati performativi e constativi (quelli che
descrivono): ogni enunciato ha una forza illocutoria, anche «piove».

`````

Negli anni Novanta la ricerca sugli agenti trasforma questa analisi in una
regola per scrivere i messaggi. Ogni messaggio fra agenti deve dichiarare in
testa, in modo esplicito, che cosa fa, e questa indicazione si chiama
**performativa**. È un campo obbligatorio, che si compila scegliendo da un
elenco finito, accanto agli altri campi del messaggio: il mittente, il
destinatario, il contenuto, la conversazione a cui il messaggio appartiene e
il messaggio a cui risponde. Le due proposte che hanno fatto scuola sono
**KQML**, sviluppato da Tim Finin e colleghi in un programma di ricerca
finanziato dalla DARPA {cite}`finin1994kqml`, e **FIPA-ACL**, lo standard
della Foundation for Intelligent Physical Agents, un consorzio nato nel 1996.
Il catalogo degli atti comunicativi di FIPA-ACL conta ventidue voci
{cite}`fipa2002acl`, e i loro nomi ne dicono già il significato: `inform` («ti
informo che»), `request` («ti chiedo di»), `agree` («va bene, lo faccio»),
`refuse` («no»), `failure` («ci ho provato e non ci sono riuscito»),
`not-understood` («non ho capito che cosa vuoi»), e altre sedici costruite
allo stesso modo.

Questa regola conta ancora oggi, anche se gli agenti sono modelli di
linguaggio che scrivono con facilità in prosa libera, perché [la prosa libera
non si può controllare in modo automatico]{.pt-matita}. Se un agente scrive
«ci penso io, più tardi», nessun programma può stabilire se ha accettato un
incarico o se lo sta rimandando. Allo stesso modo, a lavoro finito, nessuna
macchina può dire se una certa richiesta ha avuto risposta, se un impegno è
stato onorato, se una proposta è stata accettata o ignorata.

La stessa idea torna negli standard attuali per gli agenti basati su modelli
di linguaggio, che la sezione sul ciclo dell'agente ha già presentato: MCP
regola il dialogo fra un agente e i suoi strumenti, e A2A, annunciato da
Google nell'aprile 2025 {cite}`surapaneni2025a2a`, quello fra agenti. Entrambi
danno ai messaggi un tipo e uno schema, e questo permette di controllarne la
forma. Non garantisce però che gli agenti si capiscano: Cemri e colleghi
osservano errori di disallineamento anche fra agenti dello stesso framework,
che si scrivono in linguaggio naturale {cite}`cemri2025why`.

Quando il tipo è scritto sul messaggio, la conversazione cambia natura: non è
più un testo da interpretare, ma una sequenza di passi previsti. In ogni
momento ciascuno scambio si trova in uno fra pochi stati dichiarati («ho
chiesto e aspetto», «ha accettato e non ha ancora consegnato», «chiuso»), e
passa da uno stato all'altro solo con le performative lecite, inviate da chi
ha titolo per farlo. In informatica un oggetto di questo tipo si chiama
**macchina a stati finiti** (*finite-state machine*): la sua storia si può
registrare, ripercorrere dall'inizio e controllare passo per passo.

Un piccolo programma in Python mette in pratica questa idea. Un pianificatore
apre tre conversazioni, che nel codice si chiamano *fili*: chiede i dati a un
ricercatore, una stima a un analista e un controllo a un revisore. Il
programma rilegge i messaggi nell'ordine in cui sono stati scritti e, per ogni
filo, dice come è finito.

```python
from dataclasses import dataclass


@dataclass
class Messaggio:
    """La performativa dice che cosa il messaggio *fa*, non di che cosa parla."""
    performativa: str   # richiedi, accetta, rifiuta, informa, fallisci
    mittente: str
    destinatario: str
    filo: str           # a quale conversazione appartiene
    contenuto: str


# La macchina a stati del protocollo: da ogni stato, quali performative sono
# lecite e in quale stato portano.
TRANSIZIONI = {
    "aperto":    {"richiedi": "in attesa"},
    "in attesa": {"accetta": "impegnato", "rifiuta": "chiuso"},
    "impegnato": {"informa": "chiuso", "fallisci": "chiuso"},
    "chiuso":    {},
}

# Gli stati in cui la conversazione non e' finita: sono i conti aperti.
IN_SOSPESO = {"in attesa": "<- richiesta senza risposta",
              "impegnato": "<- impegno non onorato"}


def ripercorri(traccia):
    """Rilegge la traccia e restituisce lo stato finale di ogni filo.
    Solleva un errore alla prima mossa che il protocollo non prevede, o che
    arriva da chi non ha titolo per farla."""
    stati, parti = {}, {}
    for m in traccia:
        stato = stati.get(m.filo, "aperto")
        lecite = TRANSIZIONI[stato]
        if m.performativa not in lecite:
            raise ValueError(
                f"filo {m.filo}: '{m.performativa}' non e' lecita nello stato "
                f"'{stato}' (attese: {sorted(lecite) or 'nessuna'})")
        if m.performativa == "richiedi":
            parti[m.filo] = (m.mittente, m.destinatario)   # chi chiede, a chi
        elif (m.destinatario, m.mittente) != parti[m.filo]:
            raise ValueError(
                f"filo {m.filo}: risponde {m.mittente}, ma la richiesta "
                f"era per {parti[m.filo][1]}")
        stati[m.filo] = lecite[m.performativa]
    return stati


traccia = [
    Messaggio("richiedi", "pianificatore", "ricercatore", "f1", "trova i dati"),
    Messaggio("accetta",  "ricercatore", "pianificatore", "f1", "procedo"),
    Messaggio("richiedi", "pianificatore", "analista", "f2", "stima il trend"),
    Messaggio("informa",  "ricercatore", "pianificatore", "f1", "ecco la tabella"),
    Messaggio("accetta",  "analista", "pianificatore", "f2", "procedo"),
    Messaggio("richiedi", "pianificatore", "revisore", "f3", "controlla la stima"),
    Messaggio("rifiuta",  "revisore", "pianificatore", "f3", "mi manca la tabella"),
]

for filo, stato in sorted(ripercorri(traccia).items()):
    print(f"{filo}: {stato:10s} {IN_SOSPESO.get(stato, '')}".rstrip())

# Due mosse fuori protocollo, intercettate subito: una risposta su un filo gia'
# chiuso, e una consegna fatta da chi l'impegno non l'aveva preso.
fuori = [
    Messaggio("informa", "revisore", "pianificatore", "f3", "controllo fatto"),
    Messaggio("informa", "ricercatore", "pianificatore", "f2", "ecco la stima"),
]
for m in fuori:
    try:
        ripercorri(traccia + [m])
    except ValueError as errore:
        print("violazione:", errore)
```

```text
f1: chiuso
f2: impegnato  <- impegno non onorato
f3: chiuso
violazione: filo f3: 'informa' non e' lecita nello stato 'chiuso' (attese: nessuna)
violazione: filo f2: risponde ricercatore, ma la richiesta era per analista
```

Bastano una quarantina di righe, senza una sola chiamata a un modello, perché
la macchina a stati segnali fatti che una rilettura della trascrizione non
rende evidenti. L'analista ha promesso una stima e non l'ha mai consegnata: è
un **impegno pendente**. Il revisore ha provato a rispondere su un filo che
aveva già chiuso con un rifiuto, e il ricercatore a consegnare una stima che
nessuno gli aveva chiesto: sono due **violazioni di protocollo**, cioè passi
che il protocollo non prevede o che compie chi non ne ha titolo.

I due problemi si trattano in modo diverso. A un impegno pendente si rimedia
con un sollecito, oppure fissando un tempo massimo di attesa, scaduto il quale
chi non ha risposto si dà per perso; a una violazione si rimedia scartando il
messaggio. Il disallineamento fra agenti, che la {doc}`sezione sul costo del
coordinamento <costo-del-coordinamento>` elencava fra le tre famiglie di
fallimento {cite}`cemri2025why`, si manifesta spesso così, dietro una
conversazione perfettamente cortese, e il tipo del messaggio è il primo
strumento che lo rende visibile.

Dare un tipo ai messaggi è lo stesso compromesso che la sezione sul ciclo
dell'agente adotta quando impone al modello di chiamare gli strumenti con
argomenti in un formato fisso invece che in prosa: si restringe ciò che il
modello può scrivere e, in cambio, si ottiene la possibilità di controllarlo
automaticamente. Qui però cambia la scala. Il cancello di verifica descritto
nella sezione sul costo del coordinamento, cioè un controllo esterno con un
esito netto, superato o non superato, giudica una risposta alla volta. Un
protocollo giudica invece l’intera conversazione, e chiede se dal primo
messaggio all'ultimo sia una sequenza di mosse lecite.

Uno dei primi protocolli di questo tipo ha più di quarant'anni: è il Contract
Net di Reid G. Smith {cite}`smith1980contract`, che la sezione sulle topologie
ha presentato come mercato. Là interessava sapere a chi viene assegnato il
lavoro; qui interessa la forma dello scambio. Annuncio, offerta, assegnazione e
rapporto finale sono quattro messaggi, ciascuno con il proprio tipo dichiarato,
che si susseguono in un ordine fisso. Dopo l'assegnazione esiste un oggetto che
prima non c'era: un contratto, con un responsabile e una scadenza. Da quel
momento il programma sa rispondere da solo alla domanda «questo compito ha un
titolare?», senza rileggere niente, e il rapporto finale dice se il titolare ha
svolto il compito. La stessa sequenza si ritrova ogni volta che, prima di
affidare un compito, si chiede a più agenti se sono in grado di svolgerlo.

## Aggregare i giudizi: il teorema di Condorcet

Dai messaggi passiamo alle decisioni. Se più agenti hanno risposto e le
risposte sono diverse, la soluzione più ovvia è contarle e dare ragione alla
maggioranza. Dietro questa soluzione c'è il teorema più antico della materia.
Nel 1785 Nicolas de Condorcet, matematico e uomo politico, pubblica un saggio
sull'applicazione del calcolo delle probabilità alle decisioni prese a
maggioranza. La sua domanda era se una giuria numerosa giudichi meglio di un
singolo giudice. La risposta è affermativa, ma a due condizioni, e sono queste
condizioni a interessarci. La prima è che ciascun giurato, preso singolarmente,
dia la risposta giusta più della metà delle volte. La seconda è che i giurati
sbaglino in modo indipendente, cioè che l'errore di uno non cambi la
probabilità che sbaglino gli altri. Nei sistemi di agenti è la seconda a venire
meno più spesso.

`````{tab} Elementare

Nella pagina d'apertura del capitolo tre colleghi, ciascuno dei quali risponde
bene sette volte su dieci, arrivavano votando al 78% di risposte giuste, senza
che si vedesse come. Ecco il calcolo. Supponiamo che a ogni domanda le
risposte possibili siano soltanto due, che le domande siano mille, ed
elenchiamo tutti i casi possibili.

Il primo caso è che rispondano bene tutti e tre. Ciascuno ci riesce sette volte
su dieci, e perché ci riescano tutti e tre insieme bisogna moltiplicare sette
decimi per sette decimi per sette decimi: sette per sette per sette fa
trecentoquarantatré, quindi trecentoquarantatré domande su mille. Moltiplicare
in questo modo ha senso soltanto se ciascuno sbaglia per conto suo, cioè se
l'errore di uno non rende né più né meno probabile quello degli altri.

Il secondo caso è che rispondano bene in due su tre. Può succedere in tre
modi, a seconda di chi sbaglia, e ciascun modo vale sette per sette per tre
(chi sbaglia lo fa tre volte su dieci), cioè centoquarantasette su mille: in
tutto quattrocentoquarantuno.

Il terzo caso è che risponda bene uno solo: anche qui i modi sono tre,
ciascuno da sette per tre per tre, cioè sessantatré, e in tutto si arriva a
centottantanove. Nell'ultimo caso sbagliano tutti e tre, e tre per tre per tre
fa ventisette. Sommati, i quattro numeri danno mille, come deve essere.

La maggioranza ha ragione nei primi due casi, quando rispondono bene in tre o
in due: trecentoquarantatré più quattrocentoquarantuno fa
settecentottantaquattro su mille. Il gruppo dà la risposta giusta quasi otto
volte su dieci, mentre ciascuno, preso singolarmente, la dà sette volte. Il
guadagno nasce da un fatto elementare: perché il gruppo sbagli servono almeno
due errori sulla stessa domanda e, finché ciascuno risponde bene più spesso di
quanto sbagli, due errori insieme sono più rari di uno.

Con cinque persone servono tre errori insieme, e il gruppo sale a
ottantaquattro risposte giuste su cento; con nove ne servono cinque, e si
arriva a novanta. Il calcolo è lo stesso, con più casi da elencare, ed è un
lavoro adatto a un programma.

Conta però anche da quale parte della metà sta ciascuno, ed è qui che entra in
gioco la prima delle due condizioni. Se ciascuno risponde bene meno della metà
delle volte, il risultato si ribalta: con tre persone che rispondono bene
quattro volte su dieci il gruppo scende a trentacinque risposte giuste su
cento, e con nove a ventisette. In questo caso, più sono i votanti, peggio va.
[Il voto non aggiunge competenza, amplifica quella che c'è]{.pt-matita}: se
ciascuno supera la metà, spinge verso la risposta giusta; se resta sotto, verso
quella sbagliata.

`````

`````{tab} Superiore

Questo risultato è noto come teorema della giuria di Condorcet. Consideriamo
$n$ votanti che scelgono in modo indipendente fra due alternative, ciascuno
corretto con probabilità $p$, e una decisione presa a maggioranza semplice. La
probabilità che il verdetto collettivo sia corretto è

$$
P_n = \sum_{k=\lfloor n/2 \rfloor + 1}^{n} \binom{n}{k}\, p^{k}\,(1-p)^{\,n-k},
$$

dove $\binom{n}{k}$ conta i modi in cui $k$ votanti su $n$ possono essere
quelli corretti, $p^k(1-p)^{n-k}$ è la probabilità di ciascuno di quei modi, e
l'estremo inferiore della somma è la più piccola maggioranza stretta (per $n$
dispari vale $(n+1)/2$; si sceglie $n$ dispari per non dover risolvere i casi
di parità).

Il teorema ha due parti. Per $p > 1/2$ la successione $P_n$, considerata sui
valori dispari di $n$, è crescente e tende a $1$; per $p < 1/2$ è decrescente
e tende a $0$. In altri termini, [il voto amplifica la tendenza di fondo,
qualunque essa sia]{.pt-matita}: sopra la soglia la maggioranza converge alla
verità, sotto la soglia converge all'errore, e la soglia corrisponde a una
scelta fatta a caso.

Per $p = 0{,}7$ si ha $P_3 = 0{,}784$, $P_5 = 0{,}837$, $P_9 = 0{,}901$,
$P_{21} = 0{,}974$. La convergenza c'è, ma è lenta, e i rendimenti decrescono
in modo marcato: i primi due votanti aggiunti fanno guadagnare otto punti
($0{,}700 \to 0{,}784$), mentre i dodici che portano da nove a ventuno ne fanno
guadagnare sette ($0{,}901 \to 0{,}974$). Questa curva va confrontata con il
costo. La sezione sul costo del coordinamento ha mostrato che il costo cresce
come il quadrato quando a ogni turno si rilegge una trascrizione condivisa che
si allunga; nel voto, invece, i votanti non comunicano fra loro, e il costo
resta lineare in $n$. Il voto è perciò il caso più favorevole per un sistema
multi-agente.

Il teorema presuppone due sole alternative, mentre le risposte di un agente non
sono binarie. Quando le alternative sono molte, la formula non dà più
l'accuratezza del voto ma un suo limite inferiore: la risposta giusta può
vincere anche con meno della metà dei voti, perché quelli sbagliati si
disperdono su risposte diverse invece di sommarsi su un'unica risposta falsa.
Cambia anche la soglia. Consideriamo il voto di pluralità, in cui vince la
risposta che riceve più voti, e supponiamo che i voti siano indipendenti e che
ciascun votante scelga la risposta giusta con probabilità $p$ e la più
probabile fra le sbagliate con probabilità $q$. Per $n \to \infty$ la pluralità
tende alla verità non appena $p > q$, anche con $p < 1/2$
{cite}`list2001epistemic`. Ad esempio, una risposta giusta scelta con
probabilità del 40% prevale su dieci risposte sbagliate scelte ciascuna con
probabilità del 6%. La dicotomia attorno alla soglia $1/2$, enunciata dal
teorema, riguarda quindi il solo caso binario.

L'ipotesi di indipendenza si può indebolire, e la letteratura lo ha fatto in
due modi. Ladha mostra che il teorema vale anche con voti correlati, purché la
correlazione media fra i voti resti abbastanza piccola rispetto alla
competenza dei votanti {cite}`ladha1992condorcet`. Dietrich e Spiekermann
riformulano l'ipotesi come indipendenza *condizionata al problema*, cioè alla
domanda e alle cause comuni che agiscono su tutti i votanti. Mostrano poi che
in questo caso, se i problemi si dividono in facili e difficili, la
maggioranza non tende a $1$, ma alla probabilità che il problema sia facile
{cite}`dietrich2013independent`. Il modello a trappole, che vedremo fra poco,
è il caso più semplice di questo risultato, con le trappole al posto dei
problemi difficili.

`````

## L'ipotesi che non regge

Il teorema di Condorcet si regge su un'ipotesi, l’indipendenza, e nei sistemi
multi-agente costruiti oggi questa ipotesi è quasi sempre falsa. Kim e colleghi
hanno misurato quanto siano correlati gli errori di più di trecentocinquanta
modelli. Sulle domande di una
delle classifiche pubbliche che esaminano, quando due modelli sbagliano
entrambi, danno la stessa risposta sbagliata circa sei volte su dieci, mentre
scegliendo a caso fra le risposte sbagliate disponibili accadrebbe una volta su
tre. Gli errori sono molto correlati fra i modelli più grandi e più accurati,
anche quando hanno architetture diverse e vengono da fornitori diversi
{cite}`kim2025correlated`.

Dieci copie dello stesso modello, con le stesse istruzioni e davanti alla
stessa domanda, valgono molto meno di dieci votanti indipendenti, e la ragione
sta nel modo in cui sono costruite. I pesi del modello, cioè i numeri che
l'addestramento ha fissato una volta per tutte, non cambiano, e da una
risposta all'altra varia soltanto il campionamento. A ogni parola il modello
non sceglie sempre la più probabile, ma ogni tanto ne prende una vicina, e la
frequenza con cui lo fa è regolata dalla temperatura. Se la temperatura è
zero, la componente casuale scompare e le dieci copie restituiscono (quasi) la
stessa risposta: un unico parere, fotocopiato dieci volte.

Alzando la temperatura cambia il percorso lungo il quale la risposta si forma,
ma non la macchina che la produce: restano identici i pesi, i dati su cui il
modello è stato addestrato e le lacune che quei dati hanno lasciato. È lì che
ha sede un errore sistematico, ad esempio una formula memorizzata male,
un'ambiguità interpretata sempre nello stesso senso o un fatto che nei testi
di addestramento compare solo nella versione sbagliata. Un errore di questo
tipo non si disperde campionando parole vicine: non sbaglia un singolo agente,
sbagliano tutti, e tutti allo stesso modo. In quel caso la maggioranza non
corregge l'errore, ma lo certifica.

Questa previsione si può verificare in mezz'ora, ed è bene farlo prima di
fidarsi di un voto. Su un insieme di domande di cui si conosce la risposta si
conta, per ogni coppia di agenti, quante volte sbagliano *insieme*, e si
confronta questa frequenza con il prodotto delle due frequenze di errore, che
è la frequenza con cui sbaglierebbero insieme se fossero indipendenti. Se la
frequenza congiunta supera di molto il prodotto, gli errori sono correlati e
la formula di Condorcet non si applica. Non basta invece contare quante volte
gli agenti concordano sulle domande sbagliate, perché con due sole risposte
possibili due agenti che sbagliano danno per forza la stessa risposta
sbagliata.

Per ragionare con dei numeri serve un modello del fenomeno, e il più semplice
è il **modello a trappole**. Una parte delle domande sono
*trappole*: contengono l'elemento che manda fuori strada quel modello, e su di
esse sbagliano tutti gli agenti insieme. Sulle altre domande gli errori sono
indipendenti, come richiede Condorcet.

`````{tab} Elementare

Supponiamo che una domanda su cinque sia una trappola, e che sulle altre
quattro ogni agente risponda bene sette volte su otto. I numeri sono scelti in
modo che il singolo agente, sul totale delle domande, risponda bene le solite
sette volte su dieci: quattro quinti per sette ottavi fa esattamente sette
decimi. Se guardi un agente alla volta, quindi, non vedi nessuna differenza
rispetto a prima.

Quando gli agenti votano, però, le cose cambiano, anche se con tre agenti la
differenza quasi non si vede: si passa da settantotto risposte giuste su cento
a settantasette. Il calcolo si fa in due parti. Sulle venti trappole su cento
la maggioranza sbaglia sempre. Sulle altre ottanta domande ciascuno risponde
bene sette volte su otto, e l'elenco dei casi fatto per Condorcet, rifatto con
sette ottavi al posto di sette decimi, dà una maggioranza giusta novantasei
volte su cento: il novantasei per cento di ottanta fa settantasette.

Con nove agenti, dove Condorcet prometteva novanta, ci si ferma a ottanta, e
oltre non si va: con ventuno agenti si resta a ottanta, e con novantanove
ancora a ottanta. Il tetto è fissato dalla quota di domande-trappola: il
gruppo può rispondere bene al più sulle altre quattro domande su cinque, cioè
sull'ottanta per cento, qualunque sia il numero dei partecipanti.

C'è poi un aspetto più preoccupante. Sulle trappole i nove agenti non
sbagliano ciascuno per conto suo, in modi diversi: danno tutti la stessa
risposta sbagliata, all'unanimità. Chi usa l'accordo come misura della
fiducia («nove su nove, possiamo stare tranquilli») si affida al segnale più
forte nel momento in cui è più ingannevole.

Facciamo il calcolo su cento domande. Venti di quelle cento sono trappole, e
lì tutti e nove danno la stessa risposta sbagliata: sono venti unanimità,
tutte sbagliate. Delle altre ottanta domande, in quante rispondono bene tutti
e nove? Ciascuno risponde bene sette volte su otto, e perché rispondano bene
tutti e nove insieme bisogna moltiplicare sette ottavi per sette ottavi, e
così via, nove volte in tutto, una per agente. Una calcolatrice lo fa in un
secondo, e il risultato è poco più di trenta volte su cento, cioè ventiquattro
domande sulle ottanta. In tutto le unanimità sono quarantaquattro, e venti di
queste sono sbagliate: quasi una su due.

`````

`````{tab} Superiore

Sia $\lambda$ la probabilità che una domanda appartenga alla regione di errore
sistematico, in cui il voto degenera perché tutti gli agenti producono la
stessa risposta errata. Sulle domande restanti gli errori sono indipendenti, e
sia $p_0$ la probabilità che un singolo agente vi sia corretto. La
probabilità marginale che il singolo agente sia corretto è allora
$p = (1-\lambda)\,p_0$, mentre quella del voto di maggioranza vale

$$
P_n = (1-\lambda) \sum_{k=\lfloor n/2 \rfloor + 1}^{n}
      \binom{n}{k}\, p_0^{k}\,(1-p_0)^{\,n-k},
\qquad
\lim_{n \to \infty} P_n = 1 - \lambda,
$$

dove il limite vale per $p_0 > 1/2$, e il fattore $1-\lambda$ non dipende da
$n$ e fissa un tetto che nessun numero di votanti può superare. Con $\lambda =
0{,}2$ e $p_0 = 0{,}875$ si ottiene $p = 0{,}7$, lo stesso valore del caso
indipendente, ma il tetto è $0{,}8$ invece dell’$1$ di Condorcet.

Il fenomeno si descrive in generale attraverso la varianza. Per $n$ votanti
scambiabili, ciascuno con varianza $\sigma^2$ e correlazione a coppie $\rho$,
la varianza della media vale $\sigma^2\,[1 + (n-1)\rho]/n$, che per $n$
grande tende a $\sigma^2\rho$ invece che a zero. Il **numero efficace di
votanti** è quindi

$$
n_{\text{eff}} = \frac{n}{1 + (n-1)\rho}
\;\xrightarrow[n \to \infty]{}\; \frac{1}{\rho},
$$

dove $\rho$ è la correlazione fra i giudizi di due votanti qualsiasi. Con
$\rho = 0{,}5$ mille agenti equivalgono a due votanti indipendenti; con
$\rho = 0{,}2$ equivalgono a cinque. Si noti che questo numero è soltanto un
ordine di grandezza. La formula è esatta per la varianza della media, mentre
l'accuratezza della maggioranza su voti binari non è determinata dalla sola
correlazione a coppie: due meccanismi di correlazione con la stessa $\rho$
possono dare curve $P_n$ diverse, e il modello a trappole è appunto un
meccanismo particolare. La conclusione qualitativa però non cambia: la curva
si appiattisce.

È la stessa aritmetica che governa gli *ensemble* nella {doc}`sezione sugli
alberi e gli ensemble </MachineLearning/alberi-ensemble>`, dove il guadagno
del bagging deriva dalla decorrelazione fra gli alberi e non dal loro numero.
Per chi progetta un sistema la conseguenza è una sola: finché $\rho$ non è
stata misurata, il numero di agenti impiegati dice poco sul numero di giudizi
indipendenti che si ottengono, e la curva reale sta sotto quella di Condorcet.

La situazione peggiora se si considera l'unanimità. Nel modello a trappole, con
$n = 9$, la probabilità che tutti concordino è $\lambda + (1-\lambda)p_0^9 =
0{,}441$: il primo addendo corrisponde alle trappole, il secondo al caso in cui,
fuori dalle trappole, tutti e nove abbiano ragione (si trascura la coincidenza
di nove errori indipendenti, che su risposte non binarie ha probabilità
irrisoria). La probabilità che una risposta unanime sia sbagliata è dunque
$\lambda / 0{,}441 = 0{,}454$. Usato come stima della confidenza, l'accordo è un
cattivo stimatore in modo *asimmetrico*: è alto quando l'errore è sistematico,
cioè nei casi in cui servirebbe un allarme.

`````

Tutti questi numeri si calcolano con una trentina di righe di Python, che
usano soltanto la libreria standard.

```python
from math import comb


def maggioranza(n, p):
    """Probabilita' che piu' della meta' di n votanti indipendenti sia corretta."""
    return sum(comb(n, k) * p**k * (1 - p) ** (n - k)
               for k in range(n // 2 + 1, n + 1))


def maggioranza_correlata(n, p0, lam):
    """Con probabilita' lam la domanda e' una trappola e sbagliano tutti insieme;
    altrimenti ciascuno e' corretto in modo indipendente con probabilita' p0."""
    return (1 - lam) * maggioranza(n, p0)


lam, p0 = 0.2, 0.875   # cosi' il singolo agente resta corretto il 70% delle volte

print("  n   indipendenti   correlati")
for n in (1, 3, 5, 9, 21, 99):
    print(f"{n:3d}       {maggioranza(n, 0.7):.3f}         "
          f"{maggioranza_correlata(n, p0, lam):.3f}")

# Nove agenti che rispondono all'unisono: quanto vale quell'unanimita'?
concordi_giusti = (1 - lam) * p0**9
concordi_sbagliati = lam           # sulle trappole sbagliano tutti allo stesso modo
unanimi = concordi_giusti + concordi_sbagliati
print(f"\nP(unanimita' su 9) = {unanimi:.3f}, "
      f"di cui sbagliate {concordi_sbagliati / unanimi:.1%}")
```

```text
  n   indipendenti   correlati
  1       0.700         0.700
  3       0.784         0.766
  5       0.837         0.787
  9       0.901         0.798
 21       0.974         0.800
 99       1.000         0.800

P(unanimita' su 9) = 0.441, di cui sbagliate 45.4%
```

In sintesi, [fra agenti che sbagliano insieme il voto alza la correttezza solo
fino a un tetto]{.pt-matita} ($1-\lambda$, qui $0{,}80$ invece di $1$),
mentre alza la sicurezza con cui la risposta viene data molto più della
correttezza. Questo esito è pericoloso: un sistema che sbaglia mostrando
incertezza si può ancora correggere, mentre un sistema che sbaglia
presentando nove firme in calce non si corregge più.

L'indipendenza, però, non è una questione di tutto o niente: se ne può
ottenere un po’, e ogni modo di ottenerla ha un costo. Si può alzare la
temperatura, perché le risposte seguano percorsi diversi. Si possono chiedere
esplicitamente modi di ragionare diversi: risolvere il problema con una stima,
poi con un calcolo esatto, poi partendo dal risultato e procedendo a ritroso.
Si può cambiare il modo in cui la domanda è posta, riformulandola o
rimescolando l'ordine delle opzioni, e questo permette anche di scoprire
quanto la risposta dipendesse dalla formulazione. Quando è possibile, infine,
si può cambiare modello. È l'intervento che rende gli errori più diversi fra
loro, perché cambia la macchina e non solo il percorso, anche se modelli
diversi e accurati sbagliano spesso sulle stesse domande
{cite}`kim2025correlated`; ed è anche il più costoso da gestire.

Su questo meccanismo si basa la self-consistency
{cite}`wang2023selfconsistency`, che la {doc}`sezione sul prompt engineering
</IngegneriaLLM/prompt-engineering>` ha descritto come un voto di
maggioranza fra catene di ragionamento campionate, e per questa ragione
funziona: variare il modo di generare le risposte rende gli errori un po’ meno
simili fra loro. In quella sezione
compariva già la stessa riserva: il voto protegge dagli errori che cambiano da
una catena all'altra, non dall'errore che la domanda induce in tutte allo
stesso modo. Il modello a trappole traduce questa riserva in numeri. Poiché i
percorsi escono tutti dallo stesso modello, la somiglianza fra gli errori
diminuisce ma non si annulla: il tetto resta dov'era, e il guadagno reale è
sempre inferiore a quello promesso dalla formula di Condorcet.

Ne deriva un'indicazione pratica, che richiede una serata di lavoro. Invece di
scegliere il numero di agenti a intuito, si prova con tre, cinque, nove e
ventuno agenti, e ogni volta si misura quante risposte giuste dà il gruppo.
All'inizio l'accuratezza sale, poi a un certo punto smette di salire: quel
punto è il tetto, misurato invece che sperato.

La misura va fatta con cura, perché vicino al tetto le differenze sono
piccole: nel modello a trappole fra cinque e ventuno agenti c'è poco più di un
punto. Su $m$ domande, l'accuratezza di un gruppo che risponde bene
nell’80% dei casi ha un errore standard di
$\sqrt{0{,}8 \cdot 0{,}2/m} = 0{,}4/\sqrt{m}$, cioè quasi due punti con
cinquecento domande. Servono quindi molte domande, le stesse per tutti i
gruppi, e il tetto è il punto oltre il quale le differenze non superano più
questa incertezza.

## Dibattere invece di votare

Se contare i voti non basta, si può cambiare metodo: invece di aggregare le
risposte, metterle a confronto. Nel **dibattito** (*debate*) due agenti
rispondono alla stessa domanda e si contestano a vicenda, a turno; alla fine
un terzo partecipante, una persona o un altro modello, stabilisce quale dei
due ha dato l'informazione più vera e più utile. L'idea è stata proposta nel
2018 da Geoffrey Irving, Paul Christiano e Dario Amodei {cite}`irving2018ai`,
non come un prodotto ma come una linea di ricerca su un problema aperto: come
si può controllare un sistema che, su una certa questione, ne sa più di chi
lo controlla. Le regole non obbligano i due agenti a sostenere risposte
diverse, e se le risposte coincidono non c'è niente da discutere; negli
esperimenti, quindi, i ruoli si assegnano in anticipo, e un agente sostiene
una risposta mentre l'altro la contesta.

Il dibattito sfrutta un'asimmetria fra costruire una soluzione e
controllarla. Comporre un cruciverba richiede giorni, mentre verificare che
una griglia compilata sia giusta richiede minuti, e per farlo non occorre
saper comporre cruciverba. Il cruciverba, però, è il caso facile: basterebbe
farsi consegnare la griglia e controllarla, e due agenti non servirebbero. Il
dibattito è pensato per il livello successivo, quello in cui nemmeno la
verifica della griglia compilata è alla portata del giudice. Qui i turni
servono a ridurre la dimensione del problema. A ogni turno chi afferma
scompone la propria tesi in parti, chi contesta indica la parte che ritiene
falsa, e il turno successivo riparte da quella parte: alla fine il giudice
non ha davanti la griglia intera, ma una casella sola
({numref}`fig-ramo-contestato`).

```{figure} ../figures/ramo-contestato.svg
:name: fig-ramo-contestato
:alt: "Un albero di affermazioni che si apre un ramo per volta. In cima un nodo con un punto interrogativo, la domanda e la risposta che il primo contendente sostiene. Sotto compaiono tre nodi, la sua scomposizione in tre parti; il secondo contendente ne cerchia uno, quello centrale, e gli altri due restano grigi e non vengono più aperti. Sotto il nodo cerchiato compaiono altri tre nodi, e il secondo ne cerchia uno diverso, il terzo da sinistra; gli altri due restano grigi. Da quel nodo scende un tratto fino alla scritta «il giudice controlla questa, e basta». In basso i due conti: catene di ragionamento possibili nove, affermazioni messe per iscritto sei, controllate dal giudice una."
:width: 92%

Il dibattito non percorre l'albero delle affermazioni: ne apre un ramo per
volta. Il ramo lo sceglie il contendente che vuole vincere, mai il giudice:
per vincere gli conviene indicare il punto dove crede ci sia la falla.
```

`````{tab} Elementare

In un processo il giudice non ha svolto le indagini, non ha visitato il luogo
dei fatti e non ha interrogato i testimoni: da solo non arriverebbe mai alla
verità. Eppure decide, e il sistema funziona perché il suo compito è più
limitato, cioè accorgersi di quando un ragionamento non regge. Davanti a lui
ci sono due parti con interessi opposti, e ciascuna ha tutte le ragioni per
mettere in evidenza il punto debole dell'altra.

È questo che rende forte il meccanismo: se una delle due parti mente, all'altra
conviene indicare il punto in cui sta la bugia. Per farlo non deve conoscere
tutta la verità: è brava quanto chi mente, ha davanti la stessa ricostruzione
dei fatti, e le basta trovare un passaggio che non regge. Se non lo
contestasse, perderebbe la causa, ed è per questo che sceglie di contestare il
passaggio più debole.

Il processo, poi, non si esaurisce in un'udienza. Chi ha parlato per primo,
contestato su un punto, spiega quel punto più in dettaglio; l'altra parte
esamina la spiegazione e indica di nuovo il pezzo che non la convince; e si
prosegue così, restringendo ogni volta il campo. Alla fine il disaccordo si è
ridotto a un dettaglio solo, e controllare un dettaglio è alla portata di
chiunque, anche di chi non avrebbe saputo ricostruire l'intera vicenda. [Il
giudice non deve essere più bravo delle due parti: deve solo saper valutare
l'ultimo passaggio contestato]{.pt-matita}. Il numero di udienze necessarie
dipende dal caso: più è intricato, più udienze servono per arrivare a quel
dettaglio.

In questo sta anche il limite del meccanismo: tutto funziona finché il giudice
sa distinguere un argomento sbagliato da uno valido. Se invece si lascia
convincere da chi è più sicuro di sé, da chi parla con più scioltezza o da chi
usa parole difficili, il dibattito non premia chi ha ragione, ma chi è più
persuasivo, ed essere persuasivi è una qualità diversa e a volte opposta.

C'è poi un problema che non riguarda il giudice. Se accusa e difesa hanno
studiato sugli stessi libri e credono entrambe alla stessa cosa falsa, in aula
nessuno la nomina: non viene contestata, il giudice non ne sente mai parlare,
e il verdetto si decide su tutto il resto. E questo è il caso normale: due
contendenti ottenuti dallo stesso modello hanno per forza studiato sugli
stessi libri. Il processo porta alla luce i disaccordi che esistono, ma non
crea quelli che mancano.

Resta un ultimo problema, il più grave, perché colpisce proprio il vantaggio
di chi dice il vero. Chi mente può presentare una ricostruzione fatta di
moltissimi passaggi, sapendo che uno di essi è falso ma senza sapere nemmeno
lui quale. Per trovarlo l'altra parte dovrebbe controllarli tutti, uno per
uno, mentre a chi mente costruire quella ricostruzione è costato pochissimo.
In questo caso smascherare la bugia richiede molto più lavoro che inventarla.

`````

`````{tab} Superiore

Il dibattito si formalizza come un **gioco a somma zero** a due giocatori:
data una domanda e fissato un limite alla lunghezza degli interventi, i due
agenti si alternano, e alla fine un giudice con risorse di calcolo limitate
dichiara chi ha dato l'informazione più vera e utile. Gli autori propongono di
addestrare gli agenti su questo stesso gioco con il *self-play*, lo schema che
sta dietro AlphaGo, descritto nella
{doc}`sezione sulla ricerca ad albero Monte Carlo
</DeepReinforcementLearning/mcts-alphago>` e ripreso per esteso in
{doc}`Imparare insieme <imparare-insieme>`.

L'argomento teorico portato dagli autori è un'analogia con la teoria della
complessità, e chiarisce che cosa il dibattito permetta di ottenere
{cite}`irving2018ai`. Un giudice che valuta direttamente la risposta fornita
da un solo agente può decidere, con gioco ottimale, le domande della classe
**NP**, cioè quelle per cui esiste un certificato breve, verificabile in tempo
polinomiale. Il gioco del dibattito, con due agenti in competizione, arriva a
**PSPACE**, che contiene NP e tutta la gerarchia polinomiale. La ragione è
che l'alternanza fra i due giocatori corrisponde all'alternanza dei
quantificatori di una formula booleana quantificata, e su questa
corrispondenza (la PSPACE-completezza di TQBF) si regge il risultato.

Le ipotesi, però, contano, e sono tre. La prima è che i dibattenti abbiano
potenza di calcolo illimitata, e che il dibattente onesto possa usarla tutta,
perché per vincere è costretto a simulare per intero un calcolo esponenziale.
La seconda è che il giudice sia polinomiale, ma scelto in funzione del
problema. La terza è che il numero di turni cresca con il problema: a $n$
turni fissati la classe raggiunta è $\Sigma_n^P$, cioè si sale di un gradino
della gerarchia polinomiale per ogni turno. [Il guadagno viene dal fatto che
il giudice non deve esaminare l'intero albero degli argomenti]{.pt-matita}, e
non da una maggiore bravura dei dibattenti: al giudice basta seguire il ramo
che i due, con interessi opposti, hanno scelto di contestare.

Al risultato vanno affiancate tre avvertenze sostanziali. La prima è che esso
vale con gioco ottimale e con un giudice affidabile, cioè capace di valutare
correttamente l'ultimo passaggio conteso. Un giudice sensibile alla posizione
dell'intervento, alla sua lunghezza o alla somiglianza con il proprio stile
viola questa ipotesi, e il gioco premia allora la persuasione invece della
verità. Sono i tre bias dell’*LLM-as-a-judge* (*position*, *verbosity* e
*self-enhancement*) che la {doc}`sezione su LLMOps </MLOps/llmops>` riprende
con i numeri: i primi due misurati, il terzo osservato senza che si sia
potuto dimostrarlo.

La seconda avvertenza riguarda la correlazione degli errori fra copie dello
stesso modello: due dibattenti istanziati dallo stesso modello la ereditano.
Se entrambi condividono lo stesso errore sistematico, nessuno dei due lo
contesta, l'errore non entra mai nel dibattito e il giudice non ha nulla su
cui esercitare la propria verifica. Il dibattito rende *ispezionabile* il
disaccordo che c'è, non crea quello che manca.

La terza avvertenza è la più grave, perché non riguarda né il giudice né la
somiglianza fra i due dibattenti, ma colpisce l'asimmetria stessa su cui tutto
si fonda. Chi mente può scomporre la propria tesi in moltissime parti sapendo
che una è falsa, senza sapere quale. A quel punto smascherarlo richiede
all'onesto un lavoro computazionalmente intrattabile, mentre al disonesto
l'inganno non è costato quasi niente. È il problema degli **argomenti
offuscati** (*obfuscated arguments*), che Beth Barnes descrive nel 2020 a
partire da esperimenti di dibattito {cite}`barnes2020debate`: in questa
situazione non è più vero che mentire sia più difficile che confutare una
menzogna. I protocolli successivi nascono per aggirare il problema. Il
*doubly-efficient debate* elimina l'ipotesi che l'onesto debba simulare un
calcolo esponenziale {cite}`browncohen2023doubly`, e la variante
*prover-estimator*, di cui Irving è coautore, arriva a garantire la vittoria
dell'onesto con uno sforzo paragonabile a quello dell'avversario, ma solo
sotto ipotesi di stabilità {cite}`browncohen2025obfuscation`.

`````

## Quando qualcuno mente: i generali bizantini

Resta il caso più difficile, quello in cui qualcuno mente, e un teorema ne
misura la difficoltà. Nel 1982 Leslie Lamport, Robert Shostak e Marshall Pease
pubblicano un articolo destinato a diventare un classico dei sistemi
distribuiti {cite}`lamport1982byzantine`, in cui il problema è raccontato con
una storia ormai nota. Alcune divisioni di un esercito assediano una città; i
generali che le comandano comunicano solo attraverso messaggeri e devono
decidere insieme se attaccare o ritirarsi; alcuni di loro, però, sono
traditori, e possono dire cose diverse a interlocutori diversi.

Il nome ha una piccola storia editoriale, che Lamport stesso ha raccontato. La
prima versione parlava di generali albanesi, scelti perché l'Albania di
allora era un paese chiuso e sembrava improbabile che qualcuno protestasse. Fu
un collega, Jack Goldberg, a fargli notare che di albanesi ce ne sono anche
fuori dall'Albania, e allora si ripiegò su un impero ormai scomparso, che non
poteva più offendersi.

`````{tab} Elementare

Cominciamo dal caso più piccolo: tre generali, uno dei quali è un traditore,
che comunicano soltanto a voce. Uno di loro comanda, e gli altri due eseguono
gli ordini.

Mettiti nei panni di un generale leale che riceve dal comandante l'ordine
«attacca». Chiede conferma al collega, e questo risponde: «a me ha detto
ritirati». Ora il nostro generale sa che uno dei due mente, ma non ha alcun
modo di sapere quale, perché le due storie sono perfettamente simmetriche.
Potrebbe essere il comandante ad aver dato ordini diversi ai due ufficiali
sotto di lui (i luogotenenti), oppure il collega a riferire il falso. Per chi
sta all'interno le due situazioni sono indistinguibili, perché sono fatte
degli stessi messaggi.

Il fatto che i messaggi siano a voce è decisivo, perché è l'unica condizione
che lascia il bugiardo impunito. Se i messaggi fossero firmati in modo non
falsificabile, il nostro generale mostrerebbe al collega il foglio con la
firma del comandante, e chi ha mentito verrebbe scoperto subito. Restiamo
dunque ai messaggi a voce, che sono il caso difficile.

Il caso dei tre generali è il nucleo di un risultato più generale: con soli
messaggi a voce non basta che gli onesti siano la maggioranza, ma devono essere
più di due terzi. I bugiardi, quindi, devono essere meno di un terzo, e per
tollerarne uno bisogna essere almeno in quattro (uno su quattro è meno di un
terzo, uno su tre no); per due bugiardi bisogna essere almeno in sette, per tre
almeno in dieci. Ogni bugiardo in più aggiunge tre partecipanti al minimo
necessario. E non si tratta di un algoritmo che nessuno ha ancora trovato: è
dimostrato che un algoritmo capace di fare meglio non esiste.

Che cosa cambia, allora, con quattro generali? Prima di decidere, ciascuno
chiede a tutti gli altri quale ordine hanno ricevuto, raccoglie le risposte e
sceglie quella che compare più volte. Guarda i due casi possibili. Se a
mentire è il comandante, i tre luogotenenti leali si scambiano le tre versioni
che hanno ricevuto, e ciascuno si ritrova in mano lo stesso identico
mucchietto di risposte. Da mucchietti uguali traggono la stessa conclusione,
qualunque essa sia, e questo era l'obiettivo: attaccare tutti insieme o
ritirarsi tutti insieme. Se invece a mentire è un luogotenente, i due leali
hanno l'ordine vero due volte (ricevuto dal comandante e confermato dall'altro
leale) e la bugia una volta sola, e prevale l'ordine vero. Con tre
partecipanti, invece, il mucchietto contiene due sole risposte, una per parte,
e nessuna può comparire due volte: la differenza sta tutta qui.

C'è però un secondo limite, che viene ancora prima di questo. Finora abbiamo
dato per buona un'ipotesi che sembra ovvia e non lo è: che ci si accorga
quando un generale non risponde. Come fai ad accorgertene? Aspetti, e se dopo
un'ora non è arrivato niente non sai se il messaggero è morto o se è soltanto
in ritardo: dal tuo punto di vista un compagno fermo e un compagno lento sono
la stessa identica cosa. Nel 1985 tre informatici hanno dimostrato che, senza
un tempo massimo garantito per la consegna dei messaggi, nessuna procedura
fissata in anticipo può garantire l'accordo, se anche uno solo dei
partecipanti può fermarsi, senza mentire e senza fare niente di male
{cite}`fischer1985impossibility`.

I sistemi reali, perciò, prima ancora di preoccuparsi dei bugiardi, si dotano
di un orologio. Stabiliscono un tempo massimo di attesa e considerano morto
chi non ha risposto entro quel tempo, sapendo bene che ogni tanto
dichiareranno morto qualcuno che era soltanto lento. È un costo che si accetta
volentieri.

`````

`````{tab} Superiore

Formalmente, un comandante deve trasmettere un ordine a $n-1$ luogotenenti in
modo che valgano due condizioni: tutti i luogotenenti leali eseguono lo stesso
ordine e, se il comandante è leale, ogni luogotenente leale esegue proprio
l'ordine impartito. Con messaggi **orali** (consegna garantita, mittente
identificabile, assenza di un messaggio rilevabile, ma nessuna firma) il
teorema di Lamport, Shostak e Pease è un risultato di impossibilità: non
esiste alcuna soluzione se i partecipanti sono $n \le 3f$, dove $f$ è il
numero di partecipanti che possono comportarsi in modo arbitrario. Serve
dunque

$$
n \ge 3f + 1,
$$

e la condizione è anche sufficiente: l'algoritmo $\mathrm{OM}(f)$ degli autori
risolve il problema con $n \ge 3f+1$ in $f+1$ round di messaggi. Il numero di
messaggi cresce come $O(n^{f+1})$, perché a ogni round ciascun luogotenente
inoltra a tutti gli altri ciò che ha appena ricevuto. Con ipotesi diverse
cambia il limite. Con **messaggi firmati**, cioè con firme non falsificabili e
verificabili da chiunque, il vincolo dei due terzi cade, e l'algoritmo
$\mathrm{SM}(f)$ risolve il problema con qualunque numero $f$ di traditori;
sotto $n = f+2$ resta al più un generale leale, e il problema perde
significato.

Delle tre ipotesi sui messaggi orali, la terza merita attenzione, perché è
un'ipotesi sul tempo che si presenta come un dettaglio tecnico. Sono gli
autori stessi a esplicitarla, quando passano ai sistemi reali. L'assenza di un
messaggio si può rilevare in un solo modo, cioè constatando che il messaggio
non è arrivato entro un tempo prefissato, e questo richiede che esista un
tempo massimo entro il quale un messaggio viene prodotto e consegnato. La
terza ipotesi, che nell'articolo porta il nome A3, è quindi alla lettera
l'ipotesi di **sincronia**.

Senza questa ipotesi il quadro cambia natura, per una ragione che non ha niente
a che vedere con i traditori. Il risultato di Fischer, Lynch e Paterson del 1985
{cite}`fischer1985impossibility`, noto come FLP dalle iniziali degli autori,
riguarda i sistemi asincroni, nei quali ogni messaggio arriva ma non esiste
alcun limite ai ritardi di consegna né alla velocità relativa dei processi. In
un sistema di questo tipo nessun protocollo deterministico risolve il consenso
se anche un solo processo può guastarsi. E il guasto considerato è il più mite
immaginabile, cioè l'arresto: non servono malizia, messaggi contraddittori o
coalizioni di traditori, basta un processo che tace. La ragione è che in un
sistema asincrono un processo fermo e un processo lento sono indistinguibili.
Chi aspetta non può sapere se sta aspettando invano, e un protocollo che decida
comunque può essere indotto a decidere male da un ritardo abbastanza
sfortunato.

I due risultati sono due limiti che valgono in modelli diversi, e non si
possono ordinare l'uno rispetto all'altro. FLP vale nel modello più debole,
quello asincrono, e richiede soltanto che un processo possa fermarsi; $3f+1$
vale anche nel modello sincrono, ma per guasti arbitrari. La soglia dei due
terzi è quindi un costo che si sostiene dopo aver ottenuto l'ipotesi che FLP
nega, cioè un limite ai tempi.

Le vie per aggirare FLP sono tre, e sono tutte in uso. La prima è la
**sincronia parziale**, cioè i timeout: si scommette su un tempo massimo, e
quando la scommessa non riesce si accetta di aspettare ancora, non di decidere
male. La seconda è la **randomizzazione**, che rinuncia alla terminazione certa
e si accontenta della terminazione con probabilità $1$
{cite}`benor1983another`. La terza sono i **rilevatori di guasti**, cioè
oracoli esterni, necessariamente fallibili, che dichiarano quali processi sono
morti {cite}`chandra1996unreliable`.

Paxos {cite}`lamport1998part` e Raft {cite}`ongaro2014raft`, i due algoritmi
con cui si mantengono coerenti le basi di dati replicate, si basano sulla
prima via: garantiscono sempre la coerenza, ma non una decisione entro un
tempo dato, e quando la rete si comporta male smettono di avanzare invece di
sbagliare. Tollerano però processi che si *fermano*, non processi che
mentono, e per questo bastano $n \ge 2f+1$ repliche, poiché due maggioranze
qualsiasi hanno sempre un membro in comune. Il caso bizantino in sincronia
parziale richiede di nuovo $n \ge 3f+1$, e qui le firme non abbassano la
soglia, perché con ritardi senza un limite noto un leale non distingue un
traditore da un compagno lento {cite}`dwork1988consensus`. L'algoritmo
classico per questo caso è PBFT di Castro e Liskov
{cite}`castro1999practical`. La soglia $n \ge f+2$ dei messaggi firmati è, in
definitiva, un risultato del modello sincrono.

Ne discende un'osservazione di metodo che vale ben oltre i generali: un
risultato di impossibilità non afferma che qualcosa è impossibile in assoluto,
ma che è impossibile sotto certe ipotesi, e il compito dell'ingegnere è
stabilire quali ipotesi si possano assumere. In questo caso le ipotesi da
concedere sono due, e hanno costi diversi: la sincronia comporta latenza e
falsi allarmi, mentre l'ipotesi sulla lealtà richiede che i partecipanti siano
più del triplo dei bugiardi da tollerare ($n \ge 3f+1$).

`````

Un teorema sui protocolli di consenso riguarda l'intelligenza artificiale
perché si fonda su una distinzione che vale così com'è anche fra agenti. Un
partecipante **guasto** smette di rispondere, e chiunque se ne accorge: basta
aspettare un po’ e dichiararlo morto, con il rischio di scambiare ogni tanto
un partecipante lento per uno morto. Il rimedio è avere qualcuno di riserva, a
cui rivolgersi se uno tace. Un partecipante **bizantino**, cioè bugiardo,
invece risponde: risponde in tempo, in modo perfettamente plausibile, e dice
il falso. Nessuna attesa lo smaschera, perché dal punto di vista del
protocollo si sta comportando benissimo.

In questa classificazione, un modello di linguaggio che inventa un fatto e lo
afferma con sicurezza è un partecipante bizantino. Non si blocca, non
restituisce un errore, non cambia tono: produce una citazione inesistente con
lo stesso garbo con cui produce quelle vere. È questa la ragione tecnica per
cui la semplice ridondanza non basta. Con $n \ge 3f+1$ partecipanti si
tollerano $f$ bugiardi, anche d'accordo fra loro, ma non uno di più. Le copie
dello stesso modello, invece, sbagliano tutte insieme, sulla stessa domanda e
nello stesso verso: sono gli errori correlati visti a proposito del voto. Le
architetture multi-agente costruite sull'idea che «se sono in tanti, qualcuno
se ne accorgerà» contano su un'indipendenza che non hanno. Lo stesso tema è
ripreso nella {doc}`sezione su privacy e robustezza
</AIResponsabile/privacy-e-robustezza>`, dove essere robusti vuol dire
comportarsi in modo prevedibile quando qualcosa (o qualcuno) prova a farti
sbagliare.

L'analogia, però, ha dei limiti. Il teorema descrive un avversario che sceglie
la strategia peggiore possibile e può accordarsi con gli altri traditori; un
modello che sbaglia non è malevolo in questo senso, e la soglia dei due terzi
non si trasferisce come formula ai sistemi di agenti, che non hanno traditori
coordinati da tollerare. Si trasferiscono invece, e contano molto, la
classificazione dei guasti e la sua conseguenza per il progetto: [contro un
partecipante che mente con garbo, l'unica difesa è un riscontro esterno che
non passi per la sua parola]{.pt-matita}. Può essere uno strumento che misura,
una fonte che si può consultare o un programma di prova con un esito netto,
superato o non superato: è il cancello di verifica della {doc}`sezione sul
costo del coordinamento </SistemiMultiAgente/costo-del-coordinamento>`, che
qui fa da antidoto alla menzogna. Resta valida l'avvertenza che la stessa
sezione dava a proposito dei fallimenti reali: un verificatore che non ha modo
di controllare non aggiunge informazione, ma soltanto una firma
{cite}`cemri2025why`.

## Rendere visibile il disaccordo

Il teorema dei generali bizantini garantisce una proprietà, ma non un'altra.
Garantisce l’accordo, cioè che i partecipanti leali decidano tutti lo stesso
valore. Non garantisce la verità: se il comandante leale ordina una ritirata
sbagliata, il protocollo farà ritirare tutti, ordinatamente e all'unanimità.
[Consenso e correttezza sono due proprietà diverse]{.pt-matita}, e chi le
confonde rischia di costruire un sistema che sbaglia in modo coordinato.

La stessa distinzione vale per tutti i meccanismi incontrati fin qui. Scrivere
il tipo sul messaggio permette di controllare se un agente ha risposto e se ha
mantenuto un impegno, ma non lo rende più capace. Il voto amplifica la
competenza che c'è, nel bene e nel male, fino al tetto imposto dagli errori
comuni. Il dibattito rende esaminabile ciò che i due contendenti hanno scelto
di contestare, e soltanto quello. Tutti questi protocolli rendono osservabile
il disaccordo fra gli agenti; per renderli affidabili serve, in più, un
riscontro esterno.

Rendere osservabile il disaccordo è già molto, purché il sistema sia
progettato per sfruttarlo, e in pratica questo richiede tre accorgimenti.

Il primo è registrare tutti i voti, non solo la risposta vincente. Un cinque a
quattro e un nove a zero hanno lo stesso esito ma un significato molto
diverso, e chi conserva soltanto l'esito scarta l'informazione che gli
servirebbe.

Il secondo è trattare il disaccordo come un segnale da inoltrare a qualcuno,
che sia un giudice, un altro strumento o una persona, invece che come un
rumore da eliminare.

Il terzo è diffidare dell'unanimità almeno quanto del conflitto. In un gruppo
di agenti costruiti tutti allo stesso modo il consenso perfetto non prova che
la risposta sia giusta: nel modello a trappole, con nove agenti, quasi una
unanimità su due è sbagliata.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un messaggio fra agenti ha un contenuto e, separata dal contenuto, una
  funzione: dare una notizia, chiedere qualcosa, prendersi un impegno,
  rifiutare. Sono i tre biglietti sul frigorifero, che dicono quasi la stessa
  cosa e assegnano tre responsabilità diverse. Se la funzione è scritta sul
  biglietto, invece di essere lasciata all'interpretazione, a fine giornata un
  programma può dire se una richiesta ha avuto risposta, se un impegno è stato
  onorato e se a rispondere è stato chi ne aveva titolo. Uno dei primi
  protocolli di questo tipo è il Contract Net {cite}`smith1980contract`, fatto
  di annuncio, offerta, assegnazione e rapporto finale.
- Condorcet: se tre persone rispondono bene sette volte su dieci ciascuna e
  decidono a maggioranza, il gruppo risponde bene quasi otto volte su dieci, e
  con nove persone il novanta per cento delle volte. Se le risposte possibili
  sono due e ciascuno risponde bene meno della metà delle volte, votare
  *peggiora* le cose. Il voto non aggiunge competenza: amplifica quella che
  c'è, nel bene e nel male.
- Fra agenti identici l'ipotesi di indipendenza non regge. Dieci copie dello
  stesso modello con le stesse istruzioni valgono molto meno di dieci votanti
  indipendenti: sulle domande che mandano fuori strada quel modello sbagliano
  tutte insieme e allo stesso modo, e su quelle domande il voto non corregge
  l'errore, lo certifica. Il voto alza ancora la correttezza, ma solo fino a
  un tetto (l'ottanta per cento, se una domanda su cinque è una trappola), e
  alza molto di più la sicurezza con cui la risposta viene data: con nove
  agenti, quasi una unanimità su due è sbagliata.
- Un po’ di indipendenza si può ottenere facendo generare le risposte in modo
  meno prevedibile, chiedendo percorsi di ragionamento diversi, riformulando
  la domanda, cambiando modello. Su questo si basa la self-consistency
  {cite}`wang2023selfconsistency`; il guadagno però resta sempre inferiore a
  quello promesso dal calcolo di Condorcet. Per scoprire quanti agenti servono
  si prova con tre, cinque, nove e ventuno, sulle stesse domande e su molte
  domande, e si guarda quando i risultati smettono di salire.
- Il dibattito {cite}`irving2018ai` restringe il disaccordo invece di aggregare
  i voti: a ogni turno chi afferma scompone la propria tesi e chi contesta
  indica la parte che ritiene falsa, finché il disaccordo si riduce a un
  dettaglio solo. Il giudice non deve essere più bravo dei due contendenti, ma
  deve soltanto saper valutare quel dettaglio. Il meccanismo regge finché il
  giudice distingue un argomento sbagliato da uno valido, e due contendenti
  nati dallo stesso modello hanno gli stessi punti ciechi: il dibattito rende
  visibile il disaccordo che c'è, ma non crea quello che manca. Chi mente, poi,
  ha una scappatoia: scomporre la tesi in così tante parti che cercare l'errore
  richiede più lavoro che inventare la bugia {cite}`browncohen2025obfuscation`.
- I generali bizantini {cite}`lamport1982byzantine`: se qualcuno può dire cose
  diverse a persone diverse e i messaggi sono soltanto a voce, per tollerare un
  bugiardo servono almeno quattro partecipanti, per due bugiardi sette, per tre
  dieci, e si dimostra che con meno non si può fare. Il teorema riguarda
  traditori che possono anche accordarsi fra loro, quindi la soglia non si
  trasferisce così com'è a una squadra di agenti; si trasferisce invece la
  distinzione fra il guasto e il bugiardo. Un agente guasto tace, e lo si
  scopre aspettando; un agente bugiardo risponde in tempo, con garbo, e dice il
  falso, come un modello che produce una citazione inesistente con la stessa
  disinvoltura delle citazioni vere. Contro di lui aggiungere copie non serve a
  niente: serve un riscontro esterno, cioè qualcosa che si possa controllare
  senza passare dalla sua parola.
- Prima ancora dei bugiardi c'è il problema del tempo. Se nessuno garantisce
  entro quanto un messaggio arriva, visti da fuori un partecipante fermo e uno
  lento sono la stessa cosa, e basta che uno solo possa fermarsi perché
  nessuna procedura decisa in anticipo possa garantire l'accordo
  {cite}`fischer1985impossibility`. I sistemi reali si dotano quindi di un
  orologio: aspettano al massimo un certo tempo e danno per morto chi non
  risponde, sapendo che ogni tanto sbaglieranno.
- Il consenso garantisce l’accordo, mai la verità: un gruppo può ritirarsi
  tutto insieme, ordinatamente, dalla parte sbagliata.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un messaggio fra agenti ha un contenuto e una forza illocutoria, cioè ciò
  che il messaggio fa: chiedere, informare, impegnarsi, rifiutare. KQML e
  FIPA-ACL ne hanno fatto un campo obbligatorio, e la tipizzazione dei
  messaggi trasforma la conversazione in una macchina a stati ispezionabile:
  si può verificare automaticamente se una richiesta ha avuto risposta, se un
  impegno è stato onorato e se a rispondere è stato chi ne aveva titolo (una
  condizione preparatoria di Searle). Il Contract Net
  {cite}`smith1980contract` (annuncio → offerta → assegnazione → rapporto) è uno
  dei primi protocolli di questo tipo; oggi la stessa idea torna in MCP e A2A,
  che tipizzano i messaggi senza eliminare il disallineamento
  {cite}`cemri2025why`.
- Il teorema di Condorcet: con $n$ votanti indipendenti, ciascuno corretto con
  probabilità $p > 1/2$, la maggioranza tende alla verità ($p = 0{,}7$:
  $P_3 = 0{,}784$, $P_9 = 0{,}901$). Sotto $1/2$ (con due alternative) la
  maggioranza converge all'errore: il voto amplifica la tendenza di fondo.
  Con voti correlati il teorema vale finché la correlazione media è piccola
  {cite}`ladha1992condorcet`; con un'indipendenza solo condizionata al
  problema, la maggioranza tende alla probabilità che il problema sia facile,
  non a $1$ {cite}`dietrich2013independent`.
- L'ipotesi di indipendenza cade fra agenti identici, e la correlazione degli
  errori si misura anche fra modelli diversi {cite}`kim2025correlated`. Dieci
  istanze dello stesso modello, a pesi fissi, differiscono solo per il
  campionamento. Con una frazione $\lambda$ di errori sistematici il voto ha un
  tetto $1-\lambda$ ($0{,}80$ contro l’$1$ promesso), e con correlazione
  $\rho$ il numero efficace di votanti si ferma, come ordine di grandezza, a
  $1/\rho$. Il voto alza la correttezza fino a quel tetto, e la confidenza
  molto di più: con nove agenti, il 45% delle unanimità è sbagliato.
  L'indipendenza dei voti si controlla confrontando la frequenza degli errori
  congiunti con il prodotto delle frequenze di errore, e il tetto si cerca con
  molte domande, le stesse per tutti i gruppi ($\mathrm{SE} = \sqrt{p(1-p)/m}$).
- Un po’ di indipendenza si ottiene campionando a temperatura più alta,
  imponendo percorsi di ragionamento diversi, riformulando la domanda o
  cambiando modello. Su questo si basa la self-consistency
  {cite}`wang2023selfconsistency`, che però decorrela solo in parte: il
  guadagno reale è sempre minore di quello promesso da Condorcet.
- Il dibattito {cite}`irving2018ai` riduce la questione a un solo ramo
  dell'albero degli argomenti: con gioco ottimale, dibattenti illimitati e un
  giudice polinomiale scelto in funzione del problema si passa da NP a PSPACE,
  e a turni fissati si arriva a $\Sigma_n^P$. Il risultato vale solo se il
  giudice riconosce un argomento fallace; inoltre due dibattenti dello stesso
  modello ereditano la stessa correlazione, e l'asimmetria stessa cade con gli
  argomenti offuscati {cite}`barnes2020debate`, dove smascherare costa
  all'onesto più di quanto mentire costi al disonesto
  {cite}`browncohen2023doubly, browncohen2025obfuscation`.
- I generali bizantini {cite}`lamport1982byzantine`: con soli messaggi orali
  servono $n \ge 3f+1$ partecipanti per tollerarne $f$ che mentono (con le
  firme, e solo in un sistema sincrono, il vincolo cade, e il problema ha
  senso da $n = f+2$ in su). Un agente guasto tace, e lo rileva un timeout; un
  agente bizantino risponde in modo plausibile e falso, come un LLM che
  allucina con sicurezza. Contro di lui la ridondanza serve solo se i bugiardi
  sono pochi e indipendenti, e le copie dello stesso modello non lo sono: serve
  un riscontro esterno.
- Accanto a quel risultato ce n'è un altro, in un modello diverso. L'ipotesi
  A3 di Lamport, «l'assenza di un messaggio è rilevabile», è l'ipotesi di
  sincronia sotto altro nome; senza di essa, FLP
  {cite}`fischer1985impossibility` stabilisce che in un sistema asincrono
  nessun protocollo deterministico risolve il consenso se anche un solo
  processo può fermarsi, perché un processo fermo e uno lento sono
  indistinguibili. I due limiti non si ordinano l'uno rispetto all'altro: la
  soglia $3f+1$ è il costo che si sostiene *dopo* aver ottenuto la sincronia.
  Le vie per aggirare FLP sono i timeout, la randomizzazione
  {cite}`benor1983another` e i rilevatori di guasti
  {cite}`chandra1996unreliable`, e Paxos {cite}`lamport1998part` e Raft
  {cite}`ongaro2014raft` si basano sulla prima.
- Il consenso garantisce l’accordo, mai la verità.
```

`````

Resta da capire se gli agenti possano arrivare a coordinarsi imparando, e a
quali condizioni: è l'argomento della sezione su
{doc}`imparare insieme <imparare-insieme>`.
